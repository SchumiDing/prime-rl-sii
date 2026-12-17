"""Exercise the same controller standalone or embedded in a native Mooncake master."""

import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from prime_rl.transports.r3p2p.placement import Client, Placement, serve
from prime_rl.transports.r3p2p.routing import Link

IP = "127.0.0.1"
LINKS = [
    Link("slow", "fast", 1, 1200),
    Link("fast", "train", 1, 1200),
    Link("slow", "train", 25, 128),
    Link("train", "fast", 1, 1200),
    Link("fast", "slow", 2, 1100),
    Link("train", "slow", 30, 128),
]


def port():
    with socket.socket() as sock:
        sock.bind((IP, 0))
        return sock.getsockname()[1]


@pytest.fixture
def master(tmp_path):
    key = os.urandom(32)
    secret = tmp_path / "secret"
    secret.write_bytes(key)
    address = [IP, port()]
    cfg = dict(master=address, secret_file=str(secret), peers={"fast": [IP, port()]})
    if not (binary := os.getenv("R3_MASTER_BIN")):
        server = serve(address, key, Placement(LINKS))
        try:
            yield cfg, key
        finally:
            server.shutdown()
            server.server_close()
        return

    path = tmp_path / "placement.json"
    path.write_text(json.dumps(dict(**cfg, links=list(map(asdict, LINKS)))))
    args = [binary, "--rpc_address=127.0.0.1", f"--port={port()}", f"--metrics_port={port()}", "--rpc_thread_num=2"]
    proc = subprocess.Popen(args, env=dict(os.environ, MC_R3_CONFIG=str(path)))
    try:
        for _ in range(150):
            assert proc.poll() is None
            try:
                Client(address, key, "ready", 1)
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            pytest.fail("placement master failed to start")
        yield cfg, key
        assert proc.poll() is None
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(10)


def test_atomic_placement(master):
    cfg, key = master
    writers = [Client(cfg["master"], key, "slow", 16) for _ in range(8)]
    relay = Client(cfg["master"], key, "fast", 8, cfg["peers"]["fast"])
    trainer = Client(cfg["master"], key, "train", 12)
    first = writers[0]
    with pytest.raises(BufferError):
        first.call("write", blocks=[[8, "train"], [9, "train"]], peers=cfg["peers"])
    assert first.call("stats")["active"] == 0

    def reserve(client):
        return client.call("write", blocks=[[4, "train"]] * 2, peers=cfg["peers"])

    with ThreadPoolExecutor(8) as pool:
        plans = list(pool.map(reserve, writers))
    assert sum("fast" in path for _, paths in plans for path in paths) == 2
    assert first.call("stats")["occupied"] == {"slow": 64, "fast": 8}
    targets = {"slow": first.pool, "fast": relay.pool}
    with pytest.raises(BufferError):
        trainer.call("broadcast", targets=targets, size=4)
    for writer, (ticket, _) in zip(writers, plans, strict=True):
        writer.call("release", ticket=ticket)
        writer.call("release", ticket=ticket)
    ticket, (size, edges) = trainer.call("broadcast", targets=targets, size=4)
    assert size == 4
    assert edges == [["train", "fast"], ["fast", "slow"]]
    trainer.call("release", ticket=ticket)
    ticket, choice = trainer.call("read", ranges=[[4, ["slow", "fast"]]])
    assert choice == [1]
    trainer.call("release", ticket=ticket)
    assert not any(first.call("stats")["used"].values())
    first.epoch = "stale"
    with pytest.raises(ValueError, match="stale"):
        reserve(first)


@pytest.mark.parametrize("codec", ["none", "zstd"])
def test_rank_read_with_full_relay(master, codec, monkeypatch):
    pytest.importorskip("mooncake.engine")
    from prime_rl.transports.r3p2p.runtime import Reader, Writer, new_pool
    from prime_rl.transports.r3p2p.transport import relay

    cfg, key = master
    monkeypatch.setenv("PRL_NODE_IP", IP)
    staging = new_pool(dict(cfg, site="fast", capacity_mib=1), staging=True)
    server = relay(tuple(cfg["peers"]["fast"]), staging, key)
    try:
        writers = [
            Writer(
                dict(
                    cfg,
                    site="slow",
                    capacity_mib=2,
                    cp=4,
                    target="train",
                    compression=codec,
                    zstd_workers=4,
                    stages=[[0, 2], [1, 3]],
                )
            )
            for _ in range(2)
        ]
        array = np.random.default_rng(7).integers(256, size=(24576, 4, 8), dtype=np.uint8)
        body = SimpleNamespace(routed_experts=SimpleNamespace(data=array.tobytes(), shape=array.shape, dtype="uint8"))
        with ThreadPoolExecutor(2) as ex:
            records = list(ex.map(lambda w: w.put(body), writers))
        manifests = [m for _, m in records]
        assert {r["site"] for m in manifests for r in m["placed"]} == {"fast", "slow"}
        assert 0 < staging.used <= staging.capacity
        assert staging.master.call("stats")["occupied"]["fast"] == staging.used
        trainer = new_pool(dict(cfg, site="train", capacity_mib=4))

        def consume(index):
            pp, cp = divmod(index, 4)
            reader = Reader(trainer, cp, 4, pp, 2, order="zigzag")
            data, shape, dtype = reader.packed([len(array)] * 2, 0, manifests)
            segments = np.split(array[:, pp::2], 8)
            expected = np.concatenate([segments[cp], segments[7 - cp]] * 2)
            np.testing.assert_array_equal(np.frombuffer(data, dtype).reshape(shape), expected)

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(consume, range(8)))
        for writer, (pins, _) in zip(writers, records, strict=True):
            writer.release(pins)
            assert writer.publisher.pool.used == 0
        assert staging.used == trainer.used == 0
        assert not any(staging.master.call("stats")["used"].values())
    finally:
        server.shutdown()
        server.server_close()


def test_online_weight_tree(master, tmp_path):
    pytest.importorskip("mooncake.engine")
    from prime_rl.transports.r3p2p.artifacts import ArtifactPeer

    cfg, _ = master
    config = dict(
        **cfg,
        source="train",
        targets=["slow", "fast"],
        ranks={site: dict(capacity=65536) for site in ("train", "slow", "fast")},
        links=list(map(asdict, LINKS)),
    )
    (tmp_path / "train").mkdir()
    data = os.urandom(145678)
    (tmp_path / "train" / "weights").write_bytes(data)

    def transfer(site):
        peer = ArtifactPeer(config, site, IP, tmp_path)
        try:
            assert peer.transfer("step_1", tmp_path / site) == len(data)
            assert peer.pool.used == 0
            assert (tmp_path / site / "weights").read_bytes() == data
            assert peer.master.call("stats")["active"] == 0
        finally:
            peer.channels.close()

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(transfer, config["ranks"]))
    assert json.loads((tmp_path / "step_1" / "placement").read_text()) == [65536, [["train", "fast"], ["fast", "slow"]]]


def test_shared_site_budget_and_read_rollback():
    control = Placement(LINKS, {"fast": 12})
    relay = {"fast": [IP, port()]}
    for site, pool in (("train", "trainer"), ("slow", "writer"), ("fast", "staging"), ("fast", "engine")):
        control.dispatch("register", pool, site=site, capacity=64, relay=relay["fast"] if pool == "staging" else None)
    epoch = control.epoch
    ticket, paths = control.dispatch("write", "writer", epoch, blocks=[(8, "train"), (8, "train")], peers=relay)
    assert paths == [("slow", "fast", "train"), ("slow", "train")]
    weights, (size, _) = control.dispatch(
        "broadcast", "trainer", epoch, targets={"fast": "engine"}, size=10, links=[("train", "fast")]
    )
    assert size == 4
    assert control.occupied["fast"] == 12
    before = control.router.available.copy()
    with pytest.raises(ValueError, match="no readable replica"):
        control.dispatch("read", "trainer", epoch, ranges=[(4, ["fast"]), (4, ["unknown"])])
    assert control.router.available == before
    assert control.used["trainer"] == 4
    control.dispatch("release", "trainer", epoch, ticket=weights)
    control.dispatch("release", "writer", epoch, ticket=ticket)
    assert not any(control.occupied.values())


def test_master_top_p_candidates_and_r3_rollback(master, monkeypatch):
    pytest.importorskip("mooncake.engine")
    from prime_rl.transports.batch.types import RoutedExperts, SampleBody, SamplerSupport
    from prime_rl.transports.r3p2p.runtime import Reader, Writer, new_pool
    from prime_rl.transports.r3p2p.tensors import as_tensor
    from prime_rl.transports.r3p2p.transport import relay

    cfg, key = master
    monkeypatch.setenv("PRL_NODE_IP", IP)
    staging = new_pool(dict(cfg, site="fast", capacity_mib=1), staging=True)
    server = relay(tuple(cfg["peers"]["fast"]), staging, key)
    writer = Writer(dict(cfg, site="slow", capacity_mib=4, cp=4, target="train", compression="zstd", zstd_workers=2))
    trainer = new_pool(dict(cfg, site="train", capacity_mib=4))
    try:
        n = 4096
        support = SamplerSupport(
            np.arange(n * 2, dtype=np.int32).tobytes(), np.full(n, 2, np.int32).tobytes(), bytes([1]) * n
        )
        wrong = RoutedExperts(bytes(n - 1), [n - 1, 1, 1], "uint8")
        with pytest.raises(ValueError, match="rows differ"):
            writer.put(SimpleNamespace(routed_experts=wrong, sampler_support=support))
        assert writer.publisher.pool.used == staging.used == 0
        pins, manifest = writer.put(SimpleNamespace(routed_experts=None, sampler_support=support))
        assert {r["site"] for r in manifest["support"]["placed"]} == {"fast"}
        assert staging.used == writer.publisher.pool.used > 0

        def consume(rank):
            shard = Reader(trainer, rank, 4, order="zigzag").packed_support([n], 0, [manifest])
            rows = np.arange(n).reshape(8, -1)[[rank, 7 - rank]].ravel() + 1
            rows = rows[rows < n]
            np.testing.assert_array_equal(np.flatnonzero(np.frombuffer(shard.replayed, np.bool_)), rows)
            expected = np.arange(n * 2).reshape(n, 2)[rows].ravel()
            np.testing.assert_array_equal(np.frombuffer(shard.ids, np.int32), expected)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(consume, range(4)))
        assert sum(trainer.bytes.values()) == writer.publisher.pool.used
        writer.release(pins)
        assert writer.publisher.pool.used == staging.used == trainer.used == 0
        assert staging.master.call("stats")["active"] == 0

        # No router or sampler field. All ordinary columns and arbitrary
        # tensors must use the same master reservations and release path.
        states = np.random.default_rng(42).normal(size=(n, 12)).astype(np.float32)
        extras = {"encoder_states": as_tensor(states), "invalid": as_tensor(states[:-1])}
        body = SampleBody(bytes(4 * n), bytes(n), bytes(n), bytes(4 * n), bytes(4 * n), trace_tensors=extras)
        with pytest.raises(ValueError):
            writer.put(body)
        assert writer.publisher.pool.used == staging.used == 0
        del extras["invalid"]
        pins, manifest = writer.put(body)
        assert {r["site"] for r in manifest["tensors"]["encoder_states"]["placed"]} == {"fast"}
        # Local scratch smaller than one compressed frame. Preserve the
        # source and relay offsets on every bounded sub-read.
        trainer.capacity = 16 << 10
        for order in ("zigzag", "packed"):
            before = sum(trainer.bytes.values())
            for rank in range(4):
                reader = Reader(trainer, rank, 4, order=order)
                t = reader.packed_tensors([n], 0, [manifest])["encoder_states"]
                indices = [rank, 7 - rank] if order == "zigzag" else [2 * rank, 2 * rank + 1]
                assert t.data == states.reshape(8, -1, 12)[indices].tobytes()
            assert sum(trainer.bytes.values()) - before == sum(
                r["size"] for r in manifest["tensors"]["encoder_states"]["source"]
            )
        writer.release(pins)
        assert writer.publisher.pool.used == staging.used == trainer.used == 0
        assert staging.master.call("stats")["active"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_durable_capacity_and_disk_cost():
    placement = Placement([Link("src", "train", 1, 1000), Link("src", "far", 3, 1000), Link("far", "train", 4, 1000)])
    endpoint = ["localhost", 1234]
    epoch = placement.dispatch("register", "src", site="src", capacity=4)
    placement.dispatch("register", "other", site="far", capacity=4, relay=endpoint)

    def fill(ms):
        return placement.dispatch(
            "cache",
            "src",
            epoch,
            blocks=[[4, "train"]] * 3,
            peers={"far": endpoint},
            scratch=4,
            disk_latency_ms=ms,
            disk_mib_s=10,
        )

    ticket, sites = fill(5)
    assert sites == ["src", None, None]
    second, sites = fill(20)
    assert sites == ["far", None, None]
    assert placement.dispatch("stats", "src", epoch)["occupied"] == {"src": 4, "far": 4}
    for token in (ticket, second):
        placement.dispatch("release", "src", epoch, ticket=token)
    assert not any(placement.dispatch("stats", "src", epoch)["used"].values())


@pytest.mark.parametrize("remote_ms,expected", [(2, "far"), (30, "src")])
def test_local_hdd_replacement_cost(remote_ms, expected):
    mib = 1 << 20
    p = Placement(
        [Link("src", "train", 1, 10000), Link("src", "far", remote_ms, 10000), Link("far", "train", 1, 10000)]
    )
    ep = ["localhost", 1234]
    epoch = p.dispatch("register", "src", site="src", capacity=mib)
    p.dispatch("register", "other", site="far", capacity=mib, relay=ep)
    costs = dict(peers={"far": ep}, scratch=mib, disk_latency_ms=1, disk_mib_s=100, local_hdd=True)
    # 512 KiB stays protected. The incoming 512 KiB would displace a 256 KiB frame.
    protected, _ = p.dispatch("cache", "src", epoch, blocks=[(mib // 2, "train")], **costs)
    old, _ = p.dispatch("cache", "src", epoch, blocks=[(mib // 4, "train")], **costs)
    ticket, (sites, replaced) = p.dispatch(
        "cache", "src", epoch, blocks=[(mib // 2, "train")], victims=[[old, mib // 4, "train"]], **costs
    )
    assert sites == [expected]
    assert replaced == ([0] if expected == "src" else [])
    assert p.used["src"] == (mib if expected == "src" else 3 * mib // 4)
    assert p.used["other"] == (0 if expected == "src" else mib // 2)
    for lease in (old, protected, ticket):
        p.dispatch("release", "src", epoch, ticket=lease)
    assert not any(p.used.values()) and not p.leases


def test_local_hdd_return_path_and_rollback():
    p = Placement([Link("src", "train", 50, 1000), Link("src", "far", 12, 1000), Link("far", "train", 2, 1000)])
    ep = ["localhost", 1234]
    epoch = p.dispatch("register", "src", site="src", capacity=1)
    p.dispatch("register", "relay", site="far", capacity=4, relay=ep)
    opts = dict(peers={"far": ep}, scratch=4, disk_latency_ms=1, disk_mib_s=100)
    # Shared reads bypass the 50 ms link. Local reads cannot.
    _, shared = p.dispatch("cache", "src", epoch, blocks=[(4, "train")], **opts)
    assert shared == [None]
    with pytest.raises(ValueError, match="return link"):
        p.dispatch("cache", "src", epoch, blocks=[(4, "train"), (1, "unknown")], local_hdd=True, **opts)
    assert not any(p.used.values()) and not p.router.available
    _, local = p.dispatch("cache", "src", epoch, blocks=[(4, "train"), (4, "train")], local_hdd=True, **opts)
    assert local == ["far", None]


def test_hdd_sender_slots_count_against_shared_site_capacity():
    p = Placement([], site_bytes={"node": 16})
    e = p.dispatch("register", "p", site="node", capacity=16, scratch=3)
    p.dispatch("register", "q", site="node", capacity=16, scratch=3)
    opts = dict(peers={}, scratch=3, disk_latency_ms=1, disk_mib_s=120, local_hdd=True)
    ticket, plan = p.dispatch("cache", "p", e, blocks=[(10, "node"), (1, "node")], **opts)
    assert plan == ["node", None]
    with pytest.raises(BufferError):
        p.dispatch("register", "r", site="node", capacity=16, scratch=1)
    with pytest.raises(ValueError, match="victim"):
        p.dispatch("cache", "q", e, blocks=[(1, "node")], victims=[(ticket, 10, "node")], **opts)
    assert p.used["p"] == 10 and p.staging["node"] == 6
    p.dispatch("release", "p", e, ticket=ticket)
    assert not any(p.used.values())
