"""Executable recovery decisions for the sandbox replay proposal. No provider I/O."""

from dataclasses import dataclass, replace
from enum import StrEnum


class Phase(StrEnum):
    DECODE = "decode"
    DECIDED = "decided"
    TOOL_SENT = "tool_sent"
    READY = "ready"


class Action(StrEnum):
    FENCED = "fenced"
    BLOCK = "block"
    COMPLETE = "complete"
    TRAINER_REPLAY = "trainer_replay"
    ENQUEUE = "enqueue"
    RESTORE = "restore"
    SAMPLE = "sample"
    APPLY_DECISION = "apply_decision"
    READ_RESULT = "read_result"
    WAIT = "wait"


@dataclass(frozen=True)
class Boundary:
    """One sealed prefix and its matching sandbox proof, before the next action."""

    run: str
    episode: str
    trace: str
    turn: int
    prefix_sha: str
    state_id: str
    config_sha: str


@dataclass(frozen=True)
class Episode:
    boundary: Boundary
    phase: Phase
    epoch: int
    operation: str | None = None
    # Persisted before dispatch. Binds tool arguments, action ordinal and raw model output.
    decision_sha: str | None = None


@dataclass(frozen=True)
class Receipt:
    operation: str
    decision_sha: str
    before: Boundary
    after_state: str
    result_sha: str


@dataclass(frozen=True)
class Evidence:
    """Only verified records may enter the planner. None means absent, never an I/O error."""

    epoch: int
    checkpoint: int
    batch_head: int
    # Membership comes from the committed sample index, including compacted checkpoints.
    shipped_step: int | None = None
    attached: Boundary | None = None
    snapshot: Boundary | None = None
    receipt: Receipt | None = None
    running_operation: str | None = None
    compatible: bool = True
    payloads_ok: bool = True
    policy_ready: bool = True


def decide(episode: Episode, evidence: Evidence) -> Action:
    """Choose one action. The executor must recheck the epoch when acting on it."""
    e = evidence
    if e.epoch != episode.epoch:
        return Action.FENCED
    if not 0 <= e.checkpoint <= e.batch_head:
        return Action.BLOCK
    if e.shipped_step is not None:
        if not 1 <= e.shipped_step <= e.batch_head:
            return Action.BLOCK
        if e.shipped_step <= e.checkpoint:
            return Action.COMPLETE
        return Action.TRAINER_REPLAY if e.payloads_ok else Action.BLOCK

    if not e.compatible or not e.payloads_ok:
        return Action.BLOCK
    if episode.phase == Phase.READY:
        return Action.ENQUEUE

    base = episode.boundary
    if episode.phase == Phase.TOOL_SENT:
        # A snapshot preceding the call cannot prove that it had no side effects.
        if not episode.operation or not episode.decision_sha:
            return Action.BLOCK
        if e.running_operation is not None:
            if e.receipt is not None or e.running_operation != episode.operation or e.attached != base:
                return Action.BLOCK
            return Action.WAIT
        receipt = e.receipt
        if (
            receipt is None
            or receipt.operation != episode.operation
            or receipt.decision_sha != episode.decision_sha
            or receipt.before != base
            or not receipt.result_sha
            or not receipt.after_state
        ):
            return Action.BLOCK
        # A result alone cannot restore the filesystem changes made by a tool.

        required = replace(base, state_id=receipt.after_state)
        action = Action.READ_RESULT
    else:
        if e.receipt is not None or e.running_operation is not None:
            return Action.BLOCK
        required = base
        if episode.phase == Phase.DECIDED:
            if not episode.decision_sha:
                return Action.BLOCK
            action = Action.APPLY_DECISION
        elif episode.phase == Phase.DECODE:
            action = Action.SAMPLE if e.policy_ready else Action.WAIT
        else:
            return Action.BLOCK

    if e.attached is not None:
        return action if e.attached == required else Action.BLOCK
    # After a restore the executor must obtain a fresh attachment proof and plan again.
    return Action.RESTORE if e.snapshot == required else Action.BLOCK


def retained_membership(log, checkpoint: int, expected_head: int, committed: dict[tuple[str, int], int]):
    """Read one frozen BatchLog suffix for the single-trace, one-use-per-branch design.

    The caller supplies the sealed head and membership compacted into its trainer
    checkpoint. Branches here are identified within a single run lineage.
    """
    import msgspec

    from prime_rl.transports.batch.types import StepBatch

    if checkpoint < 0 or log.replay_head(checkpoint) != expected_head:
        raise ValueError("Retained log disagrees with the sealed batch head")
    if any(not 1 <= step <= checkpoint for step in committed.values()):
        raise ValueError("Invalid checkpoint membership")
    owners = dict(committed)
    decoder = msgspec.msgpack.Decoder(type=StepBatch)
    for step in range(checkpoint + 1, expected_head + 1):
        data = log.read(step)
        if data is None:
            raise ValueError(f"Missing batch {step}")
        batch = decoder.decode(data)
        if batch.trained_version != step - 1:
            raise ValueError(f"Unexpected training version at step {step}")
        for sample in batch.samples:
            key = (sample.trace_id, sample.branch_index)
            if key in owners:
                raise ValueError(f"Duplicate sample at steps {owners[key]} and {step}")
            owners[key] = step
    return owners
