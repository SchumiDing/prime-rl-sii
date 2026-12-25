"""Safety cases for the proposal. The sandbox here is a private directory on CPU."""

import hashlib
import json
import os
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import pytest
from rollout_replay_spec import Action, Boundary, Episode, Evidence, Phase, Receipt, decide

BASE = Boundary("run-a", "slot-7", "trace-12", 12, "prefix-hash", "before", "env-hash")
SENT = Episode(BASE, Phase.TOOL_SENT, epoch=4, operation="slot-7/12/0", decision_sha="decision-hash")
LIVE = Evidence(epoch=4, checkpoint=2, batch_head=4, attached=BASE)


def test_live_restart_or_matching_snapshot():
    episode = Episode(BASE, Phase.DECODE, epoch=4)
    assert decide(episode, replace(LIVE, policy_ready=False)) == Action.WAIT
    assert decide(episode, LIVE) == Action.SAMPLE
    frozen = replace(LIVE, attached=None, snapshot=BASE)
    assert decide(episode, frozen) == Action.RESTORE
    assert decide(episode, replace(frozen, snapshot=None)) == Action.BLOCK
    assert decide(episode, replace(frozen, epoch=5)) == Action.FENCED
    assert decide(episode, replace(frozen, compatible=False)) == Action.BLOCK
    assert decide(episode, replace(frozen, payloads_ok=False)) == Action.BLOCK


@pytest.mark.parametrize("field", ["run", "episode", "trace", "turn", "prefix_sha", "state_id", "config_sha"])
def test_reject_unrelated_box_or_snapshot(field):
    wrong = replace(BASE, **{field: 11 if field == "turn" else "other"})
    episode = Episode(BASE, Phase.DECODE, epoch=4)
    assert decide(episode, replace(LIVE, attached=wrong, snapshot=BASE)) == Action.BLOCK
    assert decide(episode, replace(LIVE, attached=None, snapshot=wrong)) == Action.BLOCK


def test_decision_and_tool_status():
    saved = replace(SENT, phase=Phase.DECIDED)
    assert decide(saved, LIVE) == Action.APPLY_DECISION
    assert decide(SENT, replace(LIVE, running_operation=SENT.operation)) == Action.WAIT
    assert decide(SENT, replace(LIVE, running_operation="other")) == Action.BLOCK
    assert decide(SENT, replace(LIVE, attached=None, snapshot=BASE)) == Action.BLOCK


def test_trainer_ownership_wins_over_stale_episode_record():
    ready = replace(SENT, phase=Phase.READY)
    assert decide(ready, replace(LIVE, attached=None)) == Action.ENQUEUE
    assert decide(ready, replace(LIVE, shipped_step=3)) == Action.TRAINER_REPLAY
    assert decide(SENT, replace(LIVE, shipped_step=2, payloads_ok=False)) == Action.COMPLETE
    assert decide(ready, replace(LIVE, shipped_step=3, payloads_ok=False)) == Action.BLOCK
    assert decide(ready, replace(LIVE, shipped_step=5)) == Action.BLOCK
    assert decide(ready, replace(LIVE, batch_head=1)) == Action.BLOCK


def _save(path: Path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as output:
        json.dump(value, output)
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _interrupt(root: Path, save_receipt: bool):
    _save(root / "journal", asdict(SENT))
    # One append is observable even when the caller disappears before committing the turn.
    with (root / "box" / "changes").open("ab") as f:
        f.write(b"edit\n")
        f.flush()
        os.fsync(f.fileno())
    if save_receipt:
        result = "edited one file"
        state = hashlib.sha256((root / "box" / "changes").read_bytes()).hexdigest()
        receipt = Receipt(SENT.operation, SENT.decision_sha, BASE, state, hashlib.sha256(result.encode()).hexdigest())
        _save(root / "box" / "receipt", dict(result=result, receipt=asdict(receipt)))
    os._exit(73)


@pytest.mark.parametrize("save_receipt", [False, True])
def test_process_dies_after_tool_effect(tmp_path, save_receipt):
    box = tmp_path / "box"
    box.mkdir()
    proc = get_context("spawn").Process(target=_interrupt, args=(tmp_path, save_receipt))
    proc.start()
    proc.join(10)
    assert proc.exitcode == 73
    saved = json.loads((tmp_path / "journal").read_text())
    saved["boundary"] = Boundary(**saved["boundary"])
    episode = Episode(**saved)
    state = hashlib.sha256((box / "changes").read_bytes()).hexdigest()
    after = replace(BASE, state_id=state)
    evidence = replace(LIVE, attached=after)
    if save_receipt:
        outcome = json.loads((box / "receipt").read_text())
        raw = outcome["receipt"]
        raw["before"] = Boundary(**raw["before"])
        receipt = Receipt(**raw)
        assert receipt.result_sha == hashlib.sha256(outcome["result"].encode()).hexdigest()
        evidence = replace(evidence, receipt=receipt)
        assert decide(episode, evidence) == Action.READ_RESULT
        assert decide(episode, replace(evidence, attached=None, snapshot=BASE)) == Action.BLOCK
        assert decide(episode, replace(evidence, attached=None, snapshot=after)) == Action.RESTORE
        for key in ("operation", "decision_sha", "after_state"):
            assert decide(episode, replace(evidence, receipt=replace(receipt, **{key: "bad"}))) == Action.BLOCK
        # The caller commits tool output to the prefix before requesting another turn.
        prefix = hashlib.sha256((BASE.prefix_sha + outcome["result"]).encode()).hexdigest()
        next_turn = replace(after, turn=13, prefix_sha=prefix)
        assert decide(Episode(next_turn, Phase.DECODE, 4), replace(LIVE, attached=next_turn)) == Action.SAMPLE
    else:
        assert decide(episode, evidence) == Action.BLOCK
    assert (box / "changes").read_bytes() == b"edit\n"
