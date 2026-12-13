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
