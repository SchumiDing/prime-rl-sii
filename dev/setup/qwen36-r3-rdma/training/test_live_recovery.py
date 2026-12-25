"""CPU checks for independent recovery on the prepared training runtime."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from prime_rl.transports.batch.log import BatchLog
from prime_rl.transports.r3p2p import trainer_recovery as tr
from prime_rl.transports.r3p2p import weight_relay as wr


def test_launch(tmp_path, monkeypatch):
    from prime_rl.configs.rl import RLConfig

    monkeypatch.delenv("PRL_TRAINER_RESTARTS", raising=False)
    command = ["torchrun", "--nproc-per-node=2", "train.py"]
    assert tr.elastic_command(command) is command
    monkeypatch.setenv("PRL_ROLLOUT_PATCH_DIR", str(tmp_path / "patch"))
    monkeypatch.setenv("PRL_ROLLOUT_STATE_DIR", str(tmp_path / "episodes"))
    monkeypatch.setenv("PRL_ROLLOUT_GATEWAY_URL", "http://127.0.0.1:18070")
    monkeypatch.setenv("PRL_TRAINER_RESTARTS", "1")
    cfg = tmp_path / "store.json"
    cfg.write_text(json.dumps({"offload_path": str(tmp_path / "offload")}))
    monkeypatch.setenv("PRL_R3_CONFIG", str(cfg))
    config = RLConfig.model_validate(
        dict(
            trainer={},
            orchestrator={},
            weight_broadcast=dict(type="filesystem", pull=True, delta=dict(interval=5)),
            rollout_transport=dict(retain=True),
            ckpt=dict(interval=5),
        )
    )
    tr.validate_launch(config)
    assert tr.elastic_command(command)[3:] == command
    config.trainer.env_vars["PRL_TRAINER_RESTARTS"] = "0"
    with pytest.raises(ValueError, match="both roles"):
        tr.validate_launch(config)
    monkeypatch.delenv("PRL_R3_CONFIG")
    with pytest.raises(ValueError, match="durable replay"):
        tr.validate(config.trainer)


def test_owner_and_replay(tmp_path):
    ckpt = tmp_path / "checkpoints"
    with tr.trainer_owner(tmp_path):
        with pytest.raises(RuntimeError, match="Another trainer"):
            tr.trainer_owner(tmp_path)
    with tr.trainer_owner(tmp_path):
        assert tr.restart_step(ckpt, tmp_path, 0) is None
    for step in (2, 3):
        (ckpt / f"step_{step}/trainer").mkdir(parents=True)
    (ckpt / "step_2/trainer/.metadata").touch()
    log = BatchLog(tmp_path)
    log.write(3, b"x")
    with pytest.raises(RuntimeError, match="no replay batch"):
        tr.restart_step(ckpt, tmp_path, 3)
    log.publish(3)
    with pytest.raises(RuntimeError, match="Incomplete"):
        tr.restart_step(ckpt, tmp_path, 3)
    (log.path(3).parent / "progress.pt").touch()
    assert tr.restart_step(ckpt, tmp_path, 3) == 2
    log.write(5, b"z")
    log.publish(5)
    (log.path(5).parent / "progress.pt").touch()
    with pytest.raises(RuntimeError, match="Incomplete"):
        tr.restart_step(ckpt, tmp_path, 3)


def test_window_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("PRL_TRAINER_PREFETCH_STEPS", "2")
    window = tr.Window(tmp_path, True)
    log = BatchLog(tmp_path)
    sender = SimpleNamespace(log=log, current_step=3)

    def policy(i):
        step = tmp_path / f"broadcasts/step_{i}"
        step.mkdir(parents=True)
        (step / ".finished").touch()

    async def run():
        policy(0)
        batch = SimpleNamespace(trained_version=1, min_version=0)
        with pytest.raises(ValueError, match="order"):
            await window.publish(sender, batch, b"x")
        batch.trained_version = 2
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(window.publish(sender, batch, b"x"), 0.15)
        policy(1)
        batch.min_version = 2
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(window.publish(sender, batch, b"x"), 0.15)
        policy(2)
        assert log.read(3) is None
        with pytest.raises(RuntimeError, match="cursor"):
            await window.publish(sender, batch, b"x")
        log.path(3).parent.mkdir(parents=True)
        (log.path(3).parent / "progress.pt").touch()
        await window.publish(sender, batch, b"x")
        sender.current_step = 3
        with pytest.raises(RuntimeError, match="already"):
            await window.publish(sender, batch, b"y")
        assert log.read(3) == b"x"

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.fixture
def relay(tmp_path, monkeypatch):
    monkeypatch.setattr(wr, "Pool", lambda *a, **kw: None)
    secret = tmp_path / "secret"
    secret.write_bytes(b"test" * 8)
    cfg = dict(
        source="s",
        registry=str(tmp_path / "registry"),
        broadcast_dir=str(tmp_path / "broadcasts"),
        checkpoint_dir=str(tmp_path / "ckpt"),
        secret_file=str(secret),
        chunk_bytes=4,
        workers=4,
        ranks={s: dict(cache=str(tmp_path / s), capacity=8) for s in ("s", "r", "t")},
        links=[dict(src=s, dst="t", mib_s=b, latency_ms=0.1) for s, b in (("s", 1), ("r", 1000))],
    )
    obj = wr.WeightRelay(cfg, "t", "localhost")
    assert obj.workers == 1
    return obj


def test_signature_and_commit(relay):
    trainer = wr.WeightRelay(relay.cfg, "s", "localhost")
    step = relay.roots["broadcast_dir"] / "step_3"
    request = relay.request(step, "delta")
    with pytest.raises(ValueError, match="Uncommitted"):
        trainer.describe(request)
    with pytest.raises(ValueError, match="Invalid weight request"):
        relay.resolve(dict(request, path="../step_3"))
    relay.write("nodes/s", dict(epoch=1))
    file = relay.root / "nodes/s"
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError, match="signature"):
        relay.read("nodes/s")
    relay.sites["r"]["capacity"] = 7
    with pytest.raises(ValueError, match="buffer"):
        wr.WeightRelay(relay.cfg, "r", "localhost")


def test_retry_corrupt_peer(relay, monkeypatch):
    monkeypatch.setattr(relay, "_sources", lambda _: {"s", "r"})
    sites = []

    def fetch(site, *_):
        sites.append(site)
        return b"good" if site == "s" else b"oops"

    monkeypatch.setattr(relay, "_fetch", fetch)
    assert relay.obtain("identity", 1, 4, wr._digest(b"good")) == b"good"
    assert sites == ["r", "s"] and relay.metrics["failed_reads"] == 1
    assert sum(relay.reserved.values()) == 0


def test_partial_recovery(relay, monkeypatch):
    data = b"abcdefghijkl"
    parts = [data[i : i + 4] for i in range(0, len(data), 4)]
    request = relay.request(relay.roots["broadcast_dir"] / "step_4", "delta")
    manifest = dict(
        files=[["delta/a", 5, None], ["delta/b", 7, None]],
        chunk=4,
        request=request,
        hashes=[wr._digest(part) for part in parts],
    )
    identity = wr._digest(wr._encode(manifest))
    relay.write("manifests/" + identity, manifest)
    relay.write("catalog/" + wr._digest(wr._encode(request)), dict(identity=identity))
    reads = []

    def obtain(_, index, *args):
        reads.append(index)
        if len(reads) == 3:
            raise OSError("disconnected")
        return np.frombuffer(parts[index], dtype=np.uint8)

    monkeypatch.setattr(relay, "obtain", obtain)
    with pytest.raises(OSError, match="disconnected"):
        relay.pull(request)
    dest = relay.local / identity
    assert not dest.exists()
    assert not (relay.root / f"ready/{identity}/t").exists()
    with (relay.local / (identity + ".partial") / "delta/a").open("r+b") as f:
        f.write(b"!")
    relay.pull(request)
    assert reads == [0, 1, 2, 0, 2]
    assert (dest / "delta/a").read_bytes() + (dest / "delta/b").read_bytes() == data
    assert relay.metrics["reused_bytes"] == 4
    relay.pull(request)
    assert len(reads) == 5
    relay.epoch = "new-process"
    with (dest / "delta/b").open("r+b") as f:
        f.write(b"!")
    relay.pull(request)
    assert reads == [0, 1, 2, 0, 2, 1] and (dest / "delta/b").read_bytes() == data[5:]
    relay.next_sweep = 0
    relay._sweep()
    assert dest.is_dir()
    relay.next_sweep = 0
    relay.cfg["cache_grace_s"] = 0
    relay._sweep()
    assert not dest.exists() and not (relay.root / f"ready/{identity}/t").exists()


def test_retry_checkpoint_ack(tmp_path, monkeypatch):
    import msgspec

    from prime_rl.transports import payload
    from prime_rl.transports.batch.types import SampleRef, StepBatch

    log = BatchLog(tmp_path)
    for i in range(1, 4):
        sample = SampleRef(f"store-{i}", str(i), 4, "test", "trace", 0, 1.0)
        log.write(i, msgspec.msgpack.encode(StepBatch([sample], i - 1, 0)))
        log.publish(i)
    calls = []

    def ack(stores, urls, step, committed, durable):
        assert stores == {"store-1", "store-2"} and not urls and step == committed == 2 and durable
        calls.append(stores)
        if len(calls) == 1:
            raise ConnectionError

    monkeypatch.setattr(payload, "mark_trained", ack)
    with pytest.raises(ConnectionError):
        tr.finish_checkpoint_acks(tmp_path, 2)
    assert log.read(1) and log.read(2)
    tr.finish_checkpoint_acks(tmp_path, 2)
    tr.finish_checkpoint_acks(tmp_path, 2)
    assert len(calls) == 2 and log.read(1) is None and log.read(2) is None and log.read(3)
