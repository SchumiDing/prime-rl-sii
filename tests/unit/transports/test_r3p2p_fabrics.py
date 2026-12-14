"""The fake verbs engine records protocol choice without requiring a NIC."""

import ctypes
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from prime_rl.transports.r3p2p import transport
from prime_rl.transports.r3p2p.artifacts import ArtifactPeer, schedule


def test_mixed_hop_registers_once_per_fabric(monkeypatch):
    ports = itertools.count(10000)
    operations = []

    class Engine:
        def __init__(self, proto):
            self.proto = proto

        def get_rpc_port(self):
            return next(ports)

        def register_memory(self, address, size):
            return 0

        def unregister_memory(self, address):
            return 0

        def batch_transfer_sync_read(self, session, dst, src, sizes):
            operations.append((self.proto, session))
            for d, s, n in zip(dst, src, sizes, strict=True):
                ctypes.memmove(d, s, n)
            return 0

    monkeypatch.setattr(transport, "_engine", lambda ip, proto: Engine(proto))
    far = transport.Pool("far", "x", 16)
    relay = transport.Pool("relay", "y", 16, peer_protocols={"near": "rdma"})
    near = transport.Pool("near", "z", 16, "rdma")
    data = np.arange(16, dtype=np.uint8)
    key, src = far.keep(data)
    pin, dest = relay.keep(np.empty_like(data))
    relay.read_into(dest, [src])
    assert relay.used == 16 and relay.registration_bytes == dict(tcp=16, rdma=16)
    assert near.read([dest]) == data.tobytes()
    assert operations == [("tcp", src.session), ("rdma", dest.session["rdma"])]
    assert near.protocol_bytes == dict(rdma=16) and relay.protocol_bytes == dict(tcp=16)
    near_key, target = near.keep(np.empty_like(data))
    with pytest.raises(ValueError, match="does not expose rdma"):
        near.read_into(target, [src])
    near.release(near_key)
    relay.release(pin)
    far.release(key)
    assert not any(relay.registration_bytes.values())


def test_forced_protocol_scoped_to_engine_creation(monkeypatch):
    monkeypatch.setenv("PRL_MOONCAKE_RDMA_DEVICES", "mlx5_0")
    module = pytest.importorskip("mooncake.engine")
    seen = []

    class Engine:
        def get_local_topology(self):
            return '{"cpu:0":[["mlx5_0"],[]]}'

        def initialize(self, ip, mode, fabric, devices):
            assert devices == ("mlx5_0" if fabric == "rdma" else "")
            seen.append((fabric, os.getenv("MC_FORCE_TCP"), os.getenv("MC_FORCE_HCA")))
            return 0

    monkeypatch.setattr(module, "TransferEngine", Engine)
    monkeypatch.setenv("MC_FORCE_TCP", "original")
    monkeypatch.setenv("MC_FORCE_HCA", "other")
    monkeypatch.setattr(transport, "Path", lambda name: Path(__file__).parent)
    with pytest.raises(RuntimeError, match="verbs device"):
        transport._engine("x", "rdma")
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter(["uverbs0"]))
    for fabric in ("rdma", "tcp"):
        transport._engine("x", fabric)
    assert seen == [("rdma", None, "1"), ("tcp", "1", None)]
    assert os.getenv("MC_FORCE_TCP") == "original" and os.getenv("MC_FORCE_HCA") == "other"


def test_incomplete_plan_rejected():
    cfg = dict(
        source="t",
        targets=["r"],
        ranks={r: dict(capacity=16) for r in "tr"},
        links=[],
        plan=dict(chunk_bytes=8, received_us={"r": 1}, transfers=[]),
        payload_bytes=16,
    )
    with pytest.raises(ValueError, match="incomplete"):
        list(schedule(cfg, 8))


@pytest.mark.parametrize("mode", ["broadcast", "binomial", "direct", "tree"])
def test_weight_bundle_over_tcp(tmp_path, mode):
    pytest.importorskip("mooncake.engine")
    folder = Path(__file__).resolve().parents[3] / "dev/setup/qwen36-r3-rdma"
    config = json.loads((folder / "weight-topology.json").read_text())["limited"]
    # Preserve the solved order, scale bytes down and force a second partial window.
    scale = 1 << 12
    if mode != "tree":
        plan = json.loads((folder / "weight-results.json").read_text())["limited"][mode]["best"]
        plan["chunk_bytes"] //= scale
        config["plan"] = plan
    config["payload_bytes"] //= scale
    for spec in config["ranks"].values():
        spec["capacity"] //= scale
        spec["occupied"] //= scale
        spec["preallocate_source"] = mode in ("tree", "direct")
    root = tmp_path / "trainer"
    root.mkdir()
    (root / ".finished").touch()
    (root / "dir").mkdir()
    (root / "dir" / "body").write_bytes(os.urandom(config["payload_bytes"] + 14333))
    (root / "trailer").write_bytes(b"end")

    def run(site):
        peer = ArtifactPeer(config, site, "127.0.0.1", tmp_path)
        try:
            size = peer.transfer("step_1", tmp_path / site)
            assert size == config["payload_bytes"] + 14336
            assert peer.pool.used == 0 and peer.peak <= peer.pool.capacity
        finally:
            peer.channels.close()
            peer.pool.drain()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, config["ranks"]))


def test_preallocated_source_reuses_registration_and_coalesces(monkeypatch):
    ops = []

    class Engine:
        def get_rpc_port(self):
            return 1234

        def register_memory(self, address, size):
            ops.append(("register", address, size))
            return 0

        def unregister_memory(self, address):
            ops.append(("unregister", address))
            return 0

    monkeypatch.setattr(transport, "_engine", lambda *args: Engine())
    pool = transport.Pool("source", "localhost", 32, "rdma", preallocate_source=True)
    data = np.arange(8, dtype=np.uint8)
    keys = [pool.keep(data)[0] for _ in range(4)]
    data.fill(0)
    assert pool.used == 32 and len(ops) == 1
    for i in (0, 2):
        pool.release(keys[i])
    with pytest.raises(BufferError, match="contiguous"):
        pool.keep(np.zeros(9, np.uint8))
    assert pool.used == 16
    pool.release(keys[1])
    key, reg = pool.keep(np.ones(24, np.uint8))
    assert reg.address == ops[0][1]
    pool.drain()
    np.testing.assert_array_equal(pool.live[keys[3]], np.arange(8))
    for k in (key, keys[3]):
        pool.release(k)
    assert pool.slab.holes == [(0, 32)]
    pool.drain()
    assert pool.used == 0 and pool.registration_bytes["rdma"] == 0
    assert ops == [("register", reg.address, 32), ("unregister", reg.address)]


def test_qos_scopes_and_pacing(monkeypatch):
    from prime_rl.transports.r3p2p import qos

    for name in ("TORCH_NCCL_HIGH_PRIORITY", "MC_IB_TC", "MC_IB_SL", "NCCL_IB_SL", "NCCL_IB_TC"):
        monkeypatch.delenv(name, raising=False)
    cfg = dict(qos=dict(training_high_priority_stream=True, training_tc=186, trace_tc=0, trace_sl=2))
    assert qos.configure({}, training=True) == {}
    assert qos.configure(cfg, training=True) == {"TORCH_NCCL_HIGH_PRIORITY": "1", "NCCL_IB_TC": "186"}
    assert "MC_IB_TC" not in os.environ
    assert qos.configure(cfg) == {"MC_IB_TC": "0", "MC_IB_SL": "2"}
    assert os.environ["NCCL_IB_TC"] == "186"
    for k, v in [("training_tc", 256), ("training_sl", -1), ("training_high_priority_stream", 1), ("foo", 1)]:
        with pytest.raises(ValueError):
            qos.configure({"qos": {k: v}}, training=True)
    for value in (0, float("inf"), True):
        with pytest.raises(ValueError):
            qos.ReadPacer(value)
    waits = []
    monkeypatch.setattr(qos.time, "monotonic", lambda: 100)
    monkeypatch.setattr(qos.time, "sleep", waits.append)
    pace = qos.ReadPacer(2)
    pace("a", "b", 1 << 20)
    pace("c", "b", 2 << 20)
    pace("a", "b", 1 << 20)
    assert waits == [0.5, 1.5]


def test_qos_device_selection(monkeypatch):
    from prime_rl.transports.r3p2p import qos

    for key in ("NCCL_IB_HCA", "PRL_MOONCAKE_RDMA_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    cfg = {"qos": {"training_hca": "=mlx5_0:1", "trace_devices": "mlx5_1"}}
    assert qos.configure(cfg, training=True) == {"NCCL_IB_HCA": "=mlx5_0:1"}
    assert qos.configure(cfg) == {"PRL_MOONCAKE_RDMA_DEVICES": "mlx5_1"}
    with pytest.raises(ValueError, match="trace_devices"):
        qos.configure({"qos": {"trace_devices": ""}})
    with pytest.raises(ValueError, match="preallocate_source"):
        qos.configure({"preallocate_source": "false"})


def test_training_fifo_tc_is_process_scoped(monkeypatch):
    from prime_rl.transports.r3p2p.qos import configure

    monkeypatch.setenv("NCCL_IB_FIFO_TC", "18")
    monkeypatch.setenv("NCCL_IB_TC", "186")
    assert configure({}, training=True) == {}
    cfg = {"qos": {"training_fifo_tc": 0}}
    assert configure(cfg) == {}
    assert os.environ["NCCL_IB_FIFO_TC"] == "18"
    assert configure(cfg, training=True) == {"NCCL_IB_FIFO_TC": "0"}
    assert os.environ["NCCL_IB_TC"] == "186"
    for value in (True, -1, 256, "186"):
        with pytest.raises(ValueError, match="training_fifo_tc"):
            configure({"qos": {"training_fifo_tc": value}}, training=True)
    assert os.environ["NCCL_IB_FIFO_TC"] == "0"
