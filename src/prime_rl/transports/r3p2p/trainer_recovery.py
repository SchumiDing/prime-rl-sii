"""Opt-in, trainer-only TorchElastic recovery using the durable rollout log."""

import asyncio
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def restarts():
    count = int(os.getenv("PRL_TRAINER_RESTARTS", "0"))
    if count < 0:
        raise ValueError("PRL_TRAINER_RESTARTS must be nonnegative")
    return count


def validate_launch(config):
    # A one-sided override would leave a ZMQ receiver waiting on a log-only producer.
    for name, default in (("PRL_TRAINER_RESTARTS", "0"), ("PRL_TRAINER_PREFETCH_STEPS", "2")):
        value = os.getenv(name, default)
        for role in (config, config.trainer, config.orchestrator):
            if str(role.env_vars.get(name, value)) != value:
                raise ValueError(f"Export {name} on the rl launcher for both roles")
    if restarts():
        validate(config.trainer)
        validate(config.orchestrator)


def elastic_command(command):
    """Wrap the single-host trainer group, leaving the other roles outside its restart boundary."""
    count = restarts()
    if not count:
        return command
    if not command or Path(command[0]).name != "torchrun":
        raise ValueError("Use a torchrun trainer")
    return [sys.executable, "-m", "prime_rl.transports.r3p2p.trainer_recovery", *command]


def supervise(command):
    """Create a fresh rendezvous per generation so no stale collective keys survive."""
    launcher = [sys.executable, "-m", "torch.distributed.run"]
    args = [
        arg
        for arg in command[1:]
        if not arg.startswith(
            (
                "--rdzv-id=",
                "--rdzv-endpoint=",
                "--max-restarts=",
                "--log-dir=",
                "--local-ranks-filter=",
                "--redirect=",
                "--tee=",
            )
        )
        and arg != "--standalone"
    ]
    if any(arg.startswith("--nnodes") for arg in args):
        raise ValueError("Use one supervisor for a single-host trainer group")
    stopped = False
    child = None

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    for generation in range(restarts() + 1):
        if stopped:
            return 1
        env = dict(os.environ, PRL_TRAINER_ATTEMPT=str(generation))
        child = subprocess.Popen([*launcher, "--standalone", "--max-restarts=0", *args], env=env)
        if stopped:
            child.terminate()
        code = child.wait()
        if not code or stopped or code in (-signal.SIGINT, -signal.SIGTERM, 130, 143):
            return code
        if generation < restarts():
            print(f"Trainer group exited {code}, starting generation {generation + 1}", file=sys.stderr, flush=True)
            time.sleep(min(1 + generation, 10))
    return code


def validate(config):
    from prime_rl.transports.batch.log import durable_replay

    if (
        not config.rollout_transport.retain
        or not durable_replay()
        or not getattr(config.weight_broadcast, "pull", False)
        or not getattr(config.weight_broadcast, "delta", None)
        or not config.ckpt
        or not config.ckpt.interval
        or os.getenv("PRL_SYNC_RECEIPTS")
    ):
        raise ValueError(
            "Independent trainer recovery requires durable replay, periodic DCP and sparse filesystem pull"
        )


def trainer_owner(directory):
    """Hold a single writer lock until the live master rank exits, including after a crash."""
    directory.mkdir(parents=True, exist_ok=True)
    owner = (directory / ".trainer-owner").open("a+")
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        owner.close()
        raise RuntimeError("Another trainer owns this run") from None
    return owner


def restart_step(ckpt_dir, output_dir, published):
    """Select the latest completed trainer DCP and verify the retained replay suffix."""
    from prime_rl.transports.batch.log import BatchLog
    from prime_rl.utils.pathing import resolve_latest_trainer_ckpt_step

    base = resolve_latest_trainer_ckpt_step(ckpt_dir)
    head = BatchLog(output_dir).replay_head(base or 0)
    if published > head:
        raise RuntimeError(f"Policy v{published} has no replay batch after step {head}")
    return base


def finish_checkpoint_acks(output_dir, step):
    """Recover a crash after DCP commit but before the last store ACK or log prune."""
    import msgspec

    from prime_rl.transports.batch.log import BatchLog
    from prime_rl.transports.batch.types import StepBatch
    from prime_rl.transports.payload import mark_trained
    from prime_rl.utils.pathing import get_all_ckpt_steps

    log = BatchLog(output_dir)
    decoder = msgspec.msgpack.Decoder(type=StepBatch)
    stores = set()
    for number in get_all_ckpt_steps(log.dir):
        if number > step:
            break
        payload = log.read(number)
        if payload is not None:
            stores.update(ref.url for ref in decoder.decode(payload).samples if not ref.url.startswith("file://"))
    if stores:
        mark_trained(stores, [], step, step, durable=True)
    log.prune(step)


class Window:
    """Bound producer lead against committed policies while the trainer group is offline."""

    def __init__(self, output_dir, retain):
        if not retain:
            raise ValueError("Trainer recovery needs a retained batch log")
        self.output_dir = output_dir
        self.limit = int(os.getenv("PRL_TRAINER_PREFETCH_STEPS", "2"))
        if self.limit <= 0:
            raise ValueError("PRL_TRAINER_PREFETCH_STEPS must be positive")

    async def publish(self, sender, batch, payload):
        from prime_rl.transports.weights.base import latest_finished_broadcast

        step = sender.current_step
        if batch.trained_version != step - 1:
            raise ValueError("Out of order rollout batch")
        # A batch can only pass the gate while the corresponding policy is fresh.
        need = max(0, step - self.limit, batch.min_version)
        start = time.monotonic()
        while await asyncio.to_thread(latest_finished_broadcast, self.output_dir) < need:
            await asyncio.sleep(0.1)
        sender.last_wait_s = time.monotonic() - start
        sender.last_requested_at = None
        started = time.monotonic()

        def commit():
            path = sender.log.path(step)
            if not (path.parent / "progress.pt").is_file():
                raise RuntimeError("Missing durable rollout cursor")
            if path.exists():
                raise RuntimeError(f"Batch {step} already published")
            sender.log.write(step, payload)
            sender.log.publish(step)

        await asyncio.to_thread(commit)
        sender.current_step += 1
        return time.monotonic() - started

    @staticmethod
    def poll(receiver):
        if receiver.payload is None:
            receiver.payload = receiver.log.read(receiver.current_step)
            receiver.published = receiver.payload is not None
        if not receiver.published:
            time.sleep(0.025)
        return receiver.published


if __name__ == "__main__":
    raise SystemExit(supervise(sys.argv[1:]))
