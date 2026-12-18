"""Two-host CPU fault injection. The rollout publisher lives outside torchrun."""

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from prime_rl.configs.shared import ZMQTransportConfig
from prime_rl.transports.batch.types import SampleRef, StepBatch
from prime_rl.transports.batch.zmq import BatchReceiver, BatchSender
from prime_rl.transports.r3p2p.trainer_recovery import elastic_command, restart_step, trainer_owner
from prime_rl.transports.weights.base import latest_finished_broadcast


def wait(path):
    deadline = time.monotonic() + 180
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.05)


def sample(step):
    return StepBatch(
        [SampleRef("fixture", str(step), 32, "cpu", f"episode-{step}", 0, 1.0, advantage=step / 10)], step - 1, step - 3
    )


def policy(root, step, p):
    folder = root / "broadcasts" / f"step_{step}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "sha").write_text(digest(p))
    (folder / ".finished").touch()


def digest(tensor):
    return hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()


async def publish(root, transport):
    sender = BatchSender(root, 1, transport)
    try:
        for step in range(1, 7):
            if step == 4:
                await asyncio.to_thread(wait, root / "failed-generation")
            if step == 6:
                # v3 is the durable frontier. The producer may publish v4/v5 inputs only.
                (root / "offline-published").touch()
            path = sender.log.path(step)
            path.parent.mkdir(parents=True, exist_ok=True)
            (path.parent / "progress.pt").write_text(str(step))
            await asyncio.wait_for(sender.send(sample(step)), timeout=180)
        await asyncio.to_thread(wait, root / "recovered.json")
        print((root / "recovered.json").read_text(), flush=True)
    finally:
        sender.close()


def model():
    p = torch.nn.Parameter(torch.linspace(-1, 1, 4096))
    return p, torch.optim.AdamW([p], lr=0.025)


def update(p, opt, x, distributed):
    opt.zero_grad()
    (p - x).square().mean().backward()
    if distributed:
        dist.all_reduce(p.grad)
        p.grad.div_(dist.get_world_size())
    opt.step()


def train(root, transport):
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    attempt = int(os.environ["PRL_TRAINER_ATTEMPT"])
    if rank == 0:
        owner = trainer_owner(root)
    p, opt = model()
    ckpts = root / "checkpoints"
    if attempt == 0:
        if rank == 0:
            policy(root, 0, p)
        start = 1
    else:
        assert attempt == 1
        wait(root / "offline-published")
        assert latest_finished_broadcast(root) == 3
        step = restart_step(ckpts, root, 3)
        assert step == 2
        # Initialize the optimizer slots before restoring all of them from DCP.
        update(p, opt, 0.0, False)
        state = {"weight": p.detach(), "opt": opt.state_dict()}
        dcp.load(state, checkpoint_id=ckpts / "step_2/trainer")
        opt.load_state_dict(state["opt"])
        assert digest(p) == (root / "broadcasts/step_2/sha").read_text()
        start = step + 1
    receiver = BatchReceiver(root, rank, dist.get_world_size(), start, transport)
    seen = []
    for step in range(start, 7):
        receiver.wait()
        batch = receiver.receive()
        assert batch == sample(step)
        seen.append(step)
        update(p, opt, batch.samples[0].advantage, True)
        if rank == 0:
            if attempt and step == 3:
                assert digest(p) == (root / "broadcasts/step_3/sha").read_text()
            else:
                policy(root, step, p)
        dist.barrier()
        if step in (2, 6):
            dcp.save({"weight": p.detach(), "opt": opt.state_dict()}, checkpoint_id=ckpts / f"step_{step}" / "trainer")
            if rank == 0:
                receiver.log.prune(step)
            dist.barrier()
        if step == 3 and attempt == 0:
            if rank == 0:
                (ckpts / "step_3/trainer").mkdir(parents=True)
                (root / "failed-generation").touch()
                os._exit(73)
            # The local elastic agent reaps the peer and restarts the whole trainer group.
            time.sleep(120)
            raise RuntimeError("Elastic relaunch timed out")
    receiver.close()
    assert seen == [3, 4, 5, 6]
    ref, ref_opt = model()
    for i in range(1, 7):
        update(ref, ref_opt, i / 10, False)
    assert torch.equal(ref, p)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert torch.equal(ref_opt.state[ref][key], opt.state[p][key])
    dist.barrier()
    if rank == 0:
        result = dict(
            trainer_ranks=dist.get_world_size(),
            trainer_restarts=attempt,
            rollout_processes=1,
            ckpt=2,
            interrupted_after=3,
            replayed_steps=[3],
            batches_before_restore=[4, 5],
            unique_inputs=6,
            optimizer_equal=True,
            weight_sha256=digest(p),
            committed=6,
        )
        assert not list(receiver.log.dir.glob("step_*/batch.bin"))
        (root / "result.tmp").write_text(json.dumps(result, indent=2) + "\n")
        (root / "result.tmp").replace(root / "recovered.json")
        owner.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    role, folder = sys.argv[1:]
    root = Path(folder)
    os.environ.update(PRL_TRAINER_RESTARTS="1", PRL_TRAINER_PREFETCH_STEPS="2")
    transport = ZMQTransportConfig(retain=True, port=29771)
    if role == "publisher":
        asyncio.run(publish(root, transport))
    elif role == "trainer":
        command = elastic_command(["torchrun", "--standalone", "--nproc-per-node=2", __file__, "worker", folder])
        os.execv(command[0], command)
    elif role == "worker":
        train(root, transport)
    else:
        raise ValueError(role)
