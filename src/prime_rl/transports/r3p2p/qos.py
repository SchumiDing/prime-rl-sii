"""Process-wide QoS settings for training and Mooncake. Apply before backend creation."""

import math
import os
import threading
import time


def configure(cfg, *, training=False):
    qos = cfg.get("qos", {})
    allowed = {
        "training_high_priority_stream",
        "training_tc",
        "training_fifo_tc",
        "training_sl",
        "trace_tc",
        "trace_sl",
        "read_mib_s",
        "training_hca",
        "trace_devices",
    }
    if unknown := qos.keys() - allowed:
        raise ValueError(f"unknown Mooncake QoS settings: {sorted(unknown)}")
    if type(cfg.get("preallocate_source", False)) is not bool:
        raise ValueError("preallocate_source must be boolean")
    env = {}
    key, variable = ("training_hca", "NCCL_IB_HCA") if training else ("trace_devices", "PRL_MOONCAKE_RDMA_DEVICES")
    if key in qos:
        if not isinstance(qos[key], str) or not qos[key].strip():
            raise ValueError(f"{key} must be a nonempty device selector")
        env[variable] = qos[key]
    prefix = "training" if training else "trace"
    if training and "training_high_priority_stream" in qos:
        high = qos["training_high_priority_stream"]
        if not isinstance(high, bool):
            raise ValueError("training_high_priority_stream must be boolean")
        env["TORCH_NCCL_HIGH_PRIORITY"] = str(int(high))
    fields = [("tc", 255), ("sl", 15)]
    if training:
        fields.append(("fifo_tc", 255))
    for suffix, limit in fields:
        key = f"{prefix}_{suffix}"
        if key in qos:
            val = qos[key]
            if type(val) is not int or not 0 <= val <= limit:
                raise ValueError(f"{key} must be an integer in [0, {limit}]")
            env[("NCCL_IB_" if training else "MC_IB_") + suffix.upper()] = str(val)
    os.environ.update(env)
    return env


class ReadPacer:
    """Reserve byte slots across concurrent requests to one reader pool."""

    def __init__(self, mib_s):
        if type(mib_s) not in (int, float) or not math.isfinite(mib_s) or mib_s <= 0:
            raise ValueError("read_mib_s must be positive and finite")
        self.rate = mib_s * 2**20
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def __call__(self, source, target, size):
        with self.lock:
            start = max(time.monotonic(), self.next_slot)
            self.next_slot = start + size / self.rate
        delay = start - time.monotonic()
        if delay > 0:
            time.sleep(delay)
