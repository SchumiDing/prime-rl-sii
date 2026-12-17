"""Validate all eight ranks across a complete control and restart experiment."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def rank_digest(values):
    """Hash the eight binary digests in global rank order."""
    return hashlib.sha256(b"".join(bytes.fromhex(v) for v in values)).hexdigest()


def summarize(root: Path):
    def read(phase, name):
        return json.loads((root / f"phase-{phase}" / f"{name}.json").read_text())

    epochs = set()
    phases = []
    control_bytes = {}
    inputs = updates = 0
    max_error = 0.0
    for phase, expected in enumerate(([1, 2, 3], [1, 2], [2], [2, 3])):
        receipt = read(phase, "complete")
        epochs.add(receipt.pop("epoch"))
        assert receipt["phase"] == phase and receipt["steps"] == expected
        if phase in (0, 3):
            assert receipt["charged"] == 0 and not receipt["pending"]
        else:
            assert receipt["pending"] == ["2", "3"]
            assert 0 < receipt["charged"] <= 5 * 2**20
        details = []
        for step in expected:
            rows = [read(phase, f"step-{step}-{rank}") for rank in range(8)]
            trained = not (phase == 1 and step == 2)
            first = rows[0]
            assert first["pending"] == (["2", "3"] if step < 3 else [])
            frames = first["frames"]
            assert sum(frames.values()) == 16
            disk_only = phase == 3 and step == 2
            if disk_only:
                assert frames == {"disk": 16}
            else:
                assert all(frames[s] > 0 for s in ("source", "relay", "disk"))
            received = Counter()
            for rank, row in enumerate(rows):
                assert row["step"] == step and ("loss" in row) == trained
                assert row["read"] and min(row["read"].values()) > 0
                received.update(row["read"])
                if trained:
                    assert math.isfinite(row["loss"])
                if phase == 0:
                    continue
                base = read(0, f"step-{step}-{rank}")
                assert row["input"] == base["input"]
                inputs += 1
                if trained:
                    assert row["state"] == base["state"]
                    diff = abs(row["loss"] - base["loss"])
                    assert diff < 1e-6
                    max_error = max(max_error, diff)
                    updates += 1
            assert set(received) == ({"disk"} if disk_only else {"disk", "source", "relay"})
            if phase == 0:
                control_bytes[step] = received.total()
            assert received.total() == control_bytes[step]
            digests = {"input": rank_digest(row["input"] for row in rows)}
            if trained:
                for field in ("parameters", "adamw"):
                    digests[field] = rank_digest(row["state"][field] for row in rows)
            details.append(
                dict(
                    step=step,
                    rank_sha256=digests,
                    frames=frames,
                    trained=trained,
                    mean_loss=sum(r["loss"] for r in rows) / 8 if trained else None,
                    pending=first["pending"],
                    read_bytes=dict(received),
                )
            )
        phases.append(dict(**receipt, details=details))
    assert len(epochs) == 4
    assert inputs == 40 and updates == 32
    for field in ("parameters", "adamw"):
        assert len({s["rank_sha256"][field] for s in phases[0]["details"]}) == 3
    for branch in ("control", "resumed"):
        path = root / branch
        for step in (1, 3):
            assert (path / f"ckpt-{step}" / ".metadata").is_file()
        store = path / "gpfs" / "rank-writer"
        assert int((store / "committed").read_text()) == 3
        for directory in (store / "index", store / "objects", path / "batches"):
            assert not any(directory.iterdir())
    return dict(
        master_epochs=len(epochs),
        rank_input_matches=inputs,
        rank_model_and_optimizer_matches=updates,
        max_abs_loss_error=max_error,
        phases=phases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2))
