"""Run against the prepared runtime. No GPUs or model downloads required."""

import asyncio
import json

import msgspec
import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bench_rollout_failover import anchor, apply, delta, initial

from prime_rl.transports.r3p2p import rollout_patch as rp
from prime_rl.transports.r3p2p.rollout_gateway import Gateway
from prime_rl.utils import sparse_weights as sw


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
def test_combine_overflow_and_cancellation(tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(rp, "WINDOW", 31)
    generator = torch.Generator().manual_seed(19)

    def random_bits():
        return torch.randint(256, (512 * dtype.itemsize,), generator=generator, dtype=torch.uint8).view(dtype)

    start = random_bits()
    before = start
    for step, after in enumerate([start, random_bits(), random_bits(), start, start]):
        path = tmp_path / f"step_{step}"
        delta(path, step, before, after)
        state = rp.advance(tmp_path, path)
        if step:
            assert state["base"] == 0
            patch = tmp_path / state["patch"]
            actual = apply(patch, start)
            assert torch.equal(sw.as_bits(actual), sw.as_bits(after))
            if step >= 3:
                assert not sw.read_delta(patch, None)[0]
            assert rp.recovery_plan(path, timeout=0) is None
            rp.offer(tmp_path, path, state)
            base, published = rp.recovery_plan(path, timeout=0)
            assert base == "boot" and str(patch) != published
        before = after


def test_metadata_failure_preserves_head(tmp_path):
    a = initial()
    for step in range(2):
        path = tmp_path / f"step_{step}"
        delta(path, step, a, a + step)
        head = rp.advance(tmp_path, path)
    previous = tmp_path / head["patch"]
    path = tmp_path / "step_2"
    delta(path, 2, a + 1, a + 2)
    ckpt = tmp_path / "checkpoints" / "step_2"
    (ckpt / "trainer").mkdir(parents=True)
    with pytest.raises(ValueError, match="has not committed"):
        rp.PatchWriter.checkpoint(path, ckpt)
    (ckpt / "trainer" / ".metadata").touch()
    with pytest.raises(ValueError, match="Incomplete"):
        rp.advance(tmp_path, path, ckpt)
    assert json.loads((tmp_path / "current.json").read_text()) == head and previous.is_dir()
    anchor(path, a + 2)
    new = rp.advance(tmp_path, path, ckpt)
    assert new["checkpoint"] == str(ckpt) and new["patch"] is None and not previous.exists()
    assert rp.recovery_plan(path) is None


def test_incomplete_or_damaged_input(tmp_path):
    a = initial()
    path = tmp_path / "step_0"
    delta(path, 0, a, a)
    head = rp.advance(tmp_path, path)
    path = tmp_path / "step_2"
    delta(path, 2, a, a + 2)
    with pytest.raises(ValueError, match="Non-contiguous"):
        rp.advance(tmp_path, path)
    path = tmp_path / "step_1"
    delta(path, 1, a, a + 1)
    (path / ".finished").unlink()
    with pytest.raises(ValueError, match="Uncommitted"):
        rp.advance(tmp_path, path)
    (path / ".finished").touch()
    part = path / sw.DELTA_DIR / sw.rank_part(1, 0)
    with part.open("r+b") as f:
        f.seek(-1, 2)
        damaged = f.read(1)[0] ^ 1
        f.seek(-1, 2)
        f.write(bytes([damaged]))
    with pytest.raises(sw.pyzstd.ZstdError):
        rp.advance(tmp_path, path)
    assert json.loads((tmp_path / "current.json").read_text()) == head
    assert not (path / ".rejoin.json").exists()


def test_partial_generation_is_not_exposed(tmp_path):
    async def run():
        version = tmp_path / "step_7"
        version.mkdir()
        (version / ".finished").touch()
        seen = []

        async def probe(request):
            return web.json_response(dict(version=7))

        async def ask(request):
            seen.append(await request.read())
            (path,) = gw.requests.glob("*.msgpack")
            record = msgspec.msgpack.decode(path.read_bytes())
            assert record["url"] == "/v1/completions" and "headers" not in record
            if len(seen) == 1:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(b"data: partial\n\n")
                return response
            return web.Response(text="data: complete\n\ndata: [DONE]\n\n", content_type="text/event-stream")

        def server():
            app = web.Application()
            app.router.add_get("/health", probe)
            app.router.add_get("/weight_version", probe)
            app.router.add_post("/v1/completions", ask)
            return TestServer(app)

        async with server() as first, server() as other:
            gw = Gateway(
                dict(
                    replicas=[str(node.make_url("/")) for node in (first, other)],
                    broadcast_dir=tmp_path,
                    state_dir=tmp_path,
                    probe_interval_s=0.01,
                    request_timeout_s=3,
                )
            )
            async with TestClient(TestServer(gw.app())) as client:
                async with asyncio.timeout(3):
                    while len(gw.eligible()) < 2:
                        await asyncio.sleep(0.01)
                response = await client.post("/v1/completions?private=1", data=b"request")
                assert await response.text() == "data: complete\n\ndata: [DONE]\n\n"
                assert seen == [b"request"] * 2 and not list(gw.requests.iterdir())
                assert gw.retries == 1

    asyncio.run(run())


def test_rl_config_and_trainer_publication(tmp_path, monkeypatch):
    from prime_rl.configs.rl import RLConfig
    from prime_rl.transports.weights import setup_weight_sender
    from prime_rl.transports.weights.base import WeightSender

    root = tmp_path / "patch"
    monkeypatch.setenv("PRL_ROLLOUT_PATCH_DIR", str(root))
    monkeypatch.setenv("PRL_ROLLOUT_STATE_DIR", str(tmp_path / "episodes"))
    gateway = "http://127.0.0.1:18070"
    monkeypatch.setenv("PRL_ROLLOUT_GATEWAY_URL", gateway)
    params = dict(
        trainer={},
        orchestrator={},
        weight_broadcast=dict(type="filesystem", pull=True, delta=dict(interval=5)),
        rollout_transport=dict(retain=True),
        ckpt=dict(interval=5),
    )
    config = RLConfig.model_validate(params)
    assert config.orchestrator.model.client.base_url == gateway + "/v1"
    assert config.inference is None and config.trainer.rollout_transport.retain
    sender = setup_weight_sender(tmp_path, config.trainer.weight_broadcast, None)
    assert not sender.acknowledged
    a = initial()
    try:
        for step in range(3):
            directory = sender.step_dir(step)
            delta(directory, step, a + (step - 1), a + step)
            (directory / ".finished").unlink()
            WeightSender._finish(sender, step, directory)
    finally:
        sender.close()
    state = json.loads((root / "current.json").read_text())
    assert state["base"] == 0 and state["version"] == 2
    assert torch.equal(apply(root / state["patch"], a), a + 2)
    monkeypatch.delenv("PRL_ROLLOUT_GATEWAY_URL")
    with pytest.raises(ValueError, match="needs inference servers"):
        RLConfig.model_validate(params)


def test_heartbeat_loss_and_stale_boot(tmp_path):
    async def run():
        for version in (4, 5):
            directory = tmp_path / f"step_{version}"
            directory.mkdir()
            (directory / ".finished").touch()

        release = asyncio.Event()
        lost = set()
        versions = [4, 4]
        calls = []

        def server(i):
            async def health(request):
                return web.Response(status=503 if i in lost else 200)

            async def status(request):
                return web.json_response({"version": versions[i]})

            async def ask(request):
                calls.append(i)
                (receipt,) = gw.requests.glob("*.msgpack")
                assert msgspec.msgpack.decode(receipt.read_bytes())["session"] == "turn-A"
                if len(calls) == 2:
                    # Leave the data socket open while health probes fail.
                    lost.add(i)
                    await release.wait()
                return web.json_response({"replica": i})

            app = web.Application()
            app.router.add_get("/health", health)
            app.router.add_get("/weight_version", status)
            app.router.add_post("/v1/completions", ask)
            return TestServer(app)

        async with server(0) as first, server(1) as other:
            gw = Gateway(
                dict(
                    replicas=[str(node.make_url("/")) for node in (first, other)],
                    broadcast_dir=tmp_path,
                    state_dir=tmp_path,
                    probe_interval_s=0.01,
                    request_timeout_s=4,
                )
            )
            async with TestClient(TestServer(gw.app())) as client:
                async with asyncio.timeout(6):
                    while len(gw.eligible(True)) < 2:
                        await asyncio.sleep(0.01)
                    assert not gw.eligible() and gw.floor == 5
                    versions[:] = [5, 5]
                    while len(gw.eligible()) < 2:
                        await asyncio.sleep(0.01)
                    try:
                        for _ in range(2):
                            response = await client.post(
                                "/v1/completions", data=b"tokens", headers={"X-Session-ID": "turn-A"}
                            )
                            assert (await response.json())["replica"] == calls[-1]
                    finally:
                        release.set()
                    assert len(calls) == 3 and calls[0] == calls[1] != calls[2]
                    assert not list(gw.requests.iterdir())

    asyncio.run(run())


def test_dispatch_journal_survives_until_environment_finishes(tmp_path, monkeypatch):
    import uuid
    from collections import deque
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import verifiers.v1 as vf
    from verifiers.v1.task import TaskData

    from prime_rl.orchestrator.dispatcher import Dispatcher

    async def run():
        monkeypatch.setenv("PRL_ROLLOUT_STATE_DIR", str(tmp_path))
        group_id = uuid.uuid4()
        clients = SimpleNamespace(train_client=None, finish_sessions=AsyncMock())

        async def generate(**kwargs):
            path = tmp_path / "episodes" / (kwargs["request_id"] + ".msgpack")
            saved = msgspec.msgpack.decode(path.read_bytes())
            assert saved["task"] == kwargs["task_data"]
            assert saved["group"] == str(group_id)
            assert saved["sampling"]["top_p"] == 0.95
            assert saved["cache_salt"] == kwargs["cache_salt"] == "run-4"
            assert saved["run"]["work"]["step"] == 5
            assert saved["restore"] == str(kwargs["restore"]) == "resume"
            return SimpleNamespace(traces=[])

        env = SimpleNamespace(run=generate, sampling_at=lambda step: vf.SamplingConfig(top_p=0.95))
        group = SimpleNamespace(
            kind="train",
            step=5,
            policy_version_at_start=4,
            env_name="test",
            task=SimpleNamespace(data=TaskData(idx=1, prompt="fixture")),
            episodes_to_schedule=1,
        )
        owner = SimpleNamespace(
            train_envs={"test": env},
            policy_weights_change=True,
            cache_salt_prefix="run",
            _train_generation_for=lambda name: (clients, "model", True),
            acquire=AsyncMock(),
            admissions_in_window=0,
            resumed=deque([SimpleNamespace(restore=SimpleNamespace(path="resume"))]),
            inflight={},
            live_events=[],
            _live_policy=lambda kind, name: True,
            run_id="job",
            run_name="test",
        )
        owner._run_info = lambda group: Dispatcher._run_info(owner, group)
        assert await Dispatcher.schedule_group_episode(owner, group_id, group, resumed=True)
        (task,) = owner.inflight
        await task
        clients.finish_sessions.assert_awaited_once()
        assert not list((tmp_path / "episodes").iterdir())

    asyncio.run(run())
