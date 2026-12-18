"""Three CPU hosts. Only the two independent HTTP generation servers are fault fixtures."""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp
import msgspec
import torch
import torch.distributed.checkpoint as dcp
from aiohttp import web

from prime_rl.transports.r3p2p.placement import Client
from prime_rl.transports.r3p2p.rollout_gateway import Gateway
from prime_rl.transports.r3p2p.rollout_patch import recovery_plan
from prime_rl.utils import sparse_weights as sw


def digest(weight):
    return hashlib.sha256(weight.detach().view(torch.uint8).numpy().tobytes()).hexdigest()


def delta(path, step, before, after, base=None, *, commit=True):
    """Use the trainer's real wire format with two independently encoded shards."""
    path = path / sw.DELTA_DIR
    path.mkdir(parents=True)
    name = "proj.weight"
    tensors = {name: [list(after.shape), str(after.dtype).split(".")[-1]]}
    ranks = 2 if step else 0
    manifest = dict(
        step=step, base_step=(step - 1 if base is None else base) if step else None, ranks=ranks, tensors=tensors
    )
    (path / sw.MANIFEST).write_text(json.dumps(manifest))
    for rank in range(ranks):
        width = after.numel() // 2
        offset = rank * width
        a, b = [sw.as_bits(x).reshape(-1)[offset : offset + width] for x in (before, after)]
        diff = b - a
        ids = diff.nonzero().reshape(-1)
        gaps = sw.encode_gaps(ids + offset, torch.arange(len(ids)) == 0).numpy()
        values = sw.zigzag(diff[ids]).view(torch.uint8).numpy()
        total = sw.write_rank_file(
            path / sw.rank_part(rank, 0),
            [(name, len(ids))] if len(ids) else [],
            gaps,
            values,
            tensors,
            {name: sw.bits_checksum(b, offset)},
        )
        (path / sw.rank_parts_marker(rank)).write_text(json.dumps(dict(parts=1, bytes=total)))
    if commit:
        (path.parent / ".finished").touch()


def anchor(path, weight):
    name = "proj.weight"
    writer = sw.AnchorWriter([(name, list(weight.shape), 0, weight.numel(), weight.dtype)], path, 0)
    part = weight.reshape(-1)
    writer.write_parts([(name, list(weight.shape), 0, part)], lambda x: [x.view(torch.uint8).numpy()])
    writer.add_sums([name], sw.rows_checksum(sw.as_bits(part)).view(1))
    writer.close(1)


def apply(path, weight):
    bits = sw.as_bits(weight.clone()).reshape(-1)
    with ThreadPoolExecutor(2) as pool:
        frames, sums = sw.read_delta(path, pool)
    for entries, gaps, raw in frames:
        indexes = sw.decode_gaps(torch.from_numpy(gaps), torch.tensor([n for _, n in entries]))
        bits[indexes] += torch.from_numpy(raw.copy()).view(bits.dtype)
    assert sw.bits_checksum(bits) == sums["proj.weight"]
    return bits.view(weight.dtype).reshape(weight.shape)


def reload(path):
    base, patch = recovery_plan(path, timeout=60)
    assert base != "boot" and sw.anchor_complete(Path(base))
    entry = sw.checkpoint_index(Path(base))["proj.weight"]
    values = torch.empty(entry[0], dtype=entry[1])
    sw.read_checkpoint_range(entry, 0, values.numel(), values.view(torch.uint8).reshape(-1).numpy())
    return apply(Path(patch), values)


async def until(predicate, timeout=180):
    async with asyncio.timeout(timeout):
        while not predicate():
            if (ROOT / "failed").exists():
                raise RuntimeError("A peer failed")
            await asyncio.sleep(0.05)


def initial():
    return torch.randn((64, 128), generator=torch.Generator().manual_seed(120))


async def replica(role):
    version = None if role == "returning" else 0
    weight = initial()

    async def status(request):
        return web.json_response(dict(version=version))

    async def generate(request):
        raw = await request.read()
        if role == "first":
            (ROOT / "interrupted").write_text(hashlib.sha256(raw).hexdigest())
            # The trainer will confirm the request was persisted before letting this process exit.
            await until(lambda: (ROOT / "disconnect").exists())
            os._exit(42)
        if role == "second" and (ROOT / "reverse").exists():
            (ROOT / "reverse-interrupted").write_text(hashlib.sha256(raw).hexdigest())
            os._exit(42)
        data = msgspec.json.decode(raw)
        assert data["prompt_token_ids"] == [3, 5, 7]
        return web.json_response(
            dict(
                replica=role,
                version=version,
                weight=digest(weight),
                request=hashlib.sha256(raw).hexdigest(),
                value=float(weight[0, 3]),
            )
        )

    app = web.Application()
    app.router.add_get("/health", status)
    app.router.add_get("/weight_version", status)
    app.router.add_post("/inference/v1/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    origin = HOSTS["first" if role == "returning" else role]
    await web.TCPSite(runner, origin, PORT).start()
    try:
        if role == "returning":
            (ROOT / "stale").touch()
            await until(lambda: (ROOT / "catch-up").exists())
            weight = await asyncio.to_thread(reload, ROOT / "broadcasts/step_4")
            version = 4
        for step in range(version + 1, 6):
            path = ROOT / "broadcasts" / f"step_{step}"
            await until(lambda: (path / ".finished").is_file())
            weight = await asyncio.to_thread(apply, path, weight)
            version = step
        await until(lambda: (ROOT / "done").exists())
    finally:
        await runner.cleanup()


async def trainer():
    from prime_rl.configs.rl import RLConfig
    from prime_rl.orchestrator.clients import setup_admin_plane
    from prime_rl.transports.weights import setup_weight_receiver, setup_weight_sender
    from prime_rl.transports.weights.base import WeightSender

    broadcasts = ROOT / "broadcasts"
    local = Path(os.environ["PRL_ROLLOUT_PATCH_DIR"])
    local.mkdir(parents=True, exist_ok=False, mode=0o700)
    api = Gateway(
        dict(
            replicas=[f"http://{HOSTS[n]}:{PORT}" for n in ("first", "second")],
            broadcast_dir=str(broadcasts),
            state_dir=str(local),
            probe_interval_s=0.1,
            probe_timeout_s=2,
            request_timeout_s=60,
        )
    )
    os.environ.update(PRL_ROLLOUT_GATEWAY_URL=f"http://127.0.0.1:{PORT + 1}", PRL_ROLLOUT_STATE_DIR=str(local))
    config = RLConfig.model_validate(
        dict(
            trainer={},
            orchestrator={},
            rollout_transport=dict(retain=True),
            ckpt=dict(interval=2),
            weight_broadcast=dict(type="filesystem", pull=True, delta=dict(interval=5), timeout=60),
        )
    )
    sender = setup_weight_sender(ROOT, config.trainer.weight_broadcast, None)
    admin = setup_admin_plane(config.orchestrator.model.client, "fixture")
    receiver = setup_weight_receiver(broadcasts, config.orchestrator.weight_broadcast, admin, "fixture")
    assert not sender.acknowledged and receiver.engines_pull
    writer = sender.patch_writer
    runner = web.AppRunner(api.app())
    native = Path(os.environ["R3_MASTER_BIN"])
    cfg = dict(master=[HOSTS["trainer"], PORT + 2], secret_file=str(ROOT / "secret"), links=[])
    conf = ROOT / "master.json"
    conf.write_text(json.dumps(cfg))
    api.start_master(
        dict(
            master_bin=str(native),
            master_config=str(conf),
            master_home=os.getenv("MASTER_PYTHONHOME"),
            master_args=[f"--rpc_address={HOSTS['trainer']}", f"--port={PORT + 3}", f"--metrics_port={PORT + 4}"],
        )
    )
    proc = api.master

    def epoch():
        return Client(cfg["master"], (ROOT / "secret").read_bytes(), "trainer", 1).epoch

    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", PORT + 1).start()
        weight = torch.nn.Parameter(initial())
        opt = torch.optim.AdamW([weight], lr=0.01)

        def train(step):
            before = weight.detach().clone()
            if step:
                opt.zero_grad()
                loss = (weight[:, [3, 5, 7]] - step * 0.1).square().mean()
                loss.backward()
                opt.step()
            path = broadcasts / f"step_{step}"
            after = weight.detach().clone()
            delta(path, step, before, after, commit=False)
            if step in (2, 5):
                sender.rollout_checkpoints.add(step)
            WeightSender._finish(sender, step, path)
            if step in (2, 5):
                ckpt = ROOT / "checkpoints" / path.name
                anchor(path, after)
                dcp.save(dict(model=after, optimizer=opt.state_dict()), checkpoint_id=ckpt / "trainer")
                writer.checkpoint(path, ckpt)
            return digest(after)

        checks = []
        await asyncio.to_thread(train, 0)
        await until(lambda: len(api.eligible()) == 2)
        await receiver.receive(0)
        first_epoch = epoch()
        async with aiohttp.ClientSession() as session:

            async def ask():
                async with session.post(
                    f"http://127.0.0.1:{PORT + 1}/inference/v1/generate",
                    json=dict(prompt_token_ids=[3, 5, 7], sampling_params=dict(max_tokens=4)),
                ) as response:
                    response.raise_for_status()
                    return await response.json()

            pending = asyncio.create_task(ask())
            await until(lambda: (ROOT / "interrupted").exists())
            (record,) = api.requests.glob("*.msgpack")
            saved = msgspec.msgpack.decode(record.read_bytes())
            assert saved["replica"] == api.nodes[0].url and saved["attempts"] == 1
            assert hashlib.sha256(saved["body"]).hexdigest() == (ROOT / "interrupted").read_text()
            (ROOT / "disconnect").touch()
            reply = await pending
            assert reply["replica"] == "second" and reply["request"] == (ROOT / "interrupted").read_text()
            assert reply["weight"] == digest(weight) and not record.exists()
            for step in range(1, 5):
                expected = await asyncio.to_thread(train, step)
                await receiver.receive(step)
                assert api.floor == step and len(api.eligible()) == 1
                result = await ask()
                assert result["version"] == step and result["replica"] == "second" and result["weight"] == expected
                checks.append(expected)
            await until(lambda: (broadcasts / "step_4" / ".rejoin.json").is_file())
            head = json.loads((local / "current.json").read_text())
            assert head["version"] == 4 and head["base"] == 2 and head["bytes"] > 0
            (ROOT / "restart").touch()
            await until(lambda: (ROOT / "stale").exists() and api.nodes[0].healthy)
            assert api.nodes[0].version is None and (await ask())["replica"] == "second"
            (ROOT / "catch-up").touch()
            await until(lambda: len(api.eligible()) == 2)
            answers = [await ask(), await ask()]
            assert {a["replica"] for a in answers} == {"second", "returning"}
            assert all(a["weight"] == checks[-1] for a in answers)
            # Invert the failure while the returned replica serves the recovered policy.
            (ROOT / "reverse").touch()
            api.cursor = 1
            reply = await ask()
            assert reply["replica"] == "returning" and reply["weight"] == checks[-1]
            assert reply["request"] == (ROOT / "reverse-interrupted").read_text()
            final = await asyncio.to_thread(train, 5)
            await receiver.receive(5)
            answer = await ask()
            assert answer["weight"] == final and answer["replica"] == "returning"
        await asyncio.to_thread(sender.close)
        state = json.loads((local / "current.json").read_text())
        assert state["base"] == state["version"] == 5 and state["patch"] is None
        assert not (local / head["token"]).exists() and not any(api.requests.iterdir())
        assert epoch() == first_epoch
        assert api.retries == 2
        result = dict(
            independent_server_exits=2,
            returned_replica_served_step=5,
            pull_receiver_versions=6,
            master_epoch_unchanged=True,
            trainer_processes=1,
            updates=5,
            replayed_requests=api.retries,
            survivor_steps=len(checks),
            stale_excluded=True,
            checkpoint=2,
            rejoin=4,
            compacted_bytes=head["bytes"],
            matching_weights=checks[-1],
            committed_base=state["base"],
            remaining_patch_bytes=state["bytes"],
        )
        (ROOT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
        (ROOT / "done").touch()
    finally:
        await admin.aclose()
        await runner.cleanup()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


async def main(role):
    if role in ("first", "second"):
        server = await asyncio.create_subprocess_exec(sys.executable, __file__, str(ROOT), role + "-outage")
        if await server.wait() != 42:
            raise RuntimeError("Did not interrupt an active generation")
        if role == "first":
            await until(lambda: (ROOT / "restart").exists())
            await replica("returning")
        else:
            await until(lambda: (ROOT / "done").exists())
    elif role == "trainer":
        await trainer()
    else:
        await replica(role.removesuffix("-outage"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("role", choices=["trainer", "first", "second", "first-outage", "second-outage"])
    args = parser.parse_args()
    ROOT = args.root
    HOSTS = json.loads((ROOT / "hosts.json").read_text())
    PORT = HOSTS["port"]
    try:
        asyncio.run(main(args.role))
    except BaseException:
        (ROOT / "failed").touch()
        raise
