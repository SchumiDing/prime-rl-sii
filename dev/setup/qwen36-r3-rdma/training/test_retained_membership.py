"""Integration cases for an assembled Prime-RL runtime, using small synthetic sample references."""

import msgspec
import pytest
from rollout_replay_spec import retained_membership

from prime_rl.transports.batch.log import BatchLog
from prime_rl.transports.batch.types import SampleRef, StepBatch


def publish(log, step, trace, branch=0, version=None):
    ref = SampleRef("fixture", f"{trace}-{branch}", 8, "env", trace, branch, 1.0)
    batch = StepBatch([ref], step - 1 if version is None else version, step - 3)
    log.write(step, msgspec.msgpack.encode(batch))
    (log.path(step).parent / "progress.pt").touch()
    log.publish(step)


def test_reconcile_branches(tmp_path):
    log = BatchLog(tmp_path)
    publish(log, 101, "a")
    publish(log, 102, "a", branch=1)
    log.write(103, b"unpublished")
    committed = {("previous", 0): 100}
    owners = retained_membership(log, 100, 102, committed)
    assert owners == {("previous", 0): 100, ("a", 0): 101, ("a", 1): 102}
    assert ("new", 0) not in owners
    assert committed == {("previous", 0): 100}
    with pytest.raises(ValueError, match="head"):
        retained_membership(log, 100, 103, committed)


def test_membership_hole_and_duplicates(tmp_path):
    log = BatchLog(tmp_path)
    publish(log, 102, "same")
    with pytest.raises(RuntimeError, match="Incomplete"):
        retained_membership(log, 100, 102, {})
    publish(log, 101, "same")
    with pytest.raises(ValueError, match="Duplicate"):
        retained_membership(log, 100, 102, {})
    with pytest.raises(ValueError, match="Duplicate"):
        retained_membership(log, 101, 102, {("same", 0): 101})


def test_invalid_versions(tmp_path):
    log = BatchLog(tmp_path)
    publish(log, 101, "bad-version", version=102)
    with pytest.raises(ValueError, match="version"):
        retained_membership(log, 100, 101, {})
