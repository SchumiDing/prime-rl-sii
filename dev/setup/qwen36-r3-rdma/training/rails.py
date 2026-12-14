"""Exact NCCL adapter selection and read-only, host-level RDMA traffic counters."""

import re
from pathlib import Path


def selector(names):
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", n) for n in names)
    ):
        raise ValueError("training_hcas must list individual HCA names")
    if len(set(names)) != len(names):
        raise ValueError("duplicate training HCA")
    return "=" + ",".join(f"{hca}:1" for hca in names)


def snapshot(root=Path("/sys/class/infiniband")):
    result = {}
    for path in root.glob("*/ports/1/counters/port_xmit_data"):
        try:
            # Both InfiniBand data counters are expressed in four-byte units.
            result[path.parents[3].name] = {
                "tx": 4 * int(path.read_text()),
                "rx": 4 * int(path.with_name("port_rcv_data").read_text()),
            }
        except OSError as exc:
            print(f"Port counters unavailable for {path}: {exc}", flush=True)
    return result


def delta(before, after):
    changes = {}
    for hca in before.keys() & after.keys():
        values = {key: after[hca][key] - value for key, value in before[hca].items()}
        if min(values.values()) < 0:
            raise ValueError(f"Counter reset on {hca}")
        changes[hca] = values
    return dict(sorted(changes.items()))


def rail_arms(quota, compare_streams, rep):
    """Pair streams within a load, reversing both orders every other repeat."""
    arms = [("solo", 0), ("tc", 0), ("tc", quota)]
    if compare_streams:
        high = {"solo": "high-solo", "tc": "both"}
        arms = [(mode, n) for normal, n in arms for mode in (normal, high[normal])]
    return arms[::-1] if rep % 2 else arms
