"""Compact committed Prime-RL weight deltas in a trainer-side CPU process."""

from __future__ import annotations

import errno
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np

from prime_rl.utils import sparse_weights as sw

WINDOW = 1 << 20


def _sync(path):
    with path.open("rb") as file:
        os.fsync(file.fileno())


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path, obj):
    tmp = path.with_name("." + uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj))
    _sync(tmp)
    tmp.replace(path)
    _sync_dir(path.parent)


def _dtype(tensors, name):
    size = sw.bits_dtype(tensors[name][1]).itemsize
    if size not in (1, 2, 4):
        raise ValueError("Unsupported sparse storage width")
    return np.dtype(f"<i{size}")


def _spill(source, tensors, spool, windows):
    """Stream rank files once. Partition by HF coordinate, independent of rank sharding."""
    manifest = sw.read_manifest(source)
    if manifest["tensors"] != tensors:
        raise ValueError("Sparse layout changed without a new base")
    directory = source / sw.DELTA_DIR
    checksums = {}
    for rank in range(manifest["ranks"]):
        marker = json.loads((directory / sw.rank_parts_marker(rank)).read_text())
        if (directory / sw.rank_failed_marker(rank)).exists():
            raise ValueError("Cannot compact a failed rank")
        total = 0
        for part in range(marker["parts"]):
            with (directory / sw.rank_part(rank, part)).open("rb") as f:
                total += os.fstat(f.fileno()).st_size
                frames, partial = sw._rank_file_frames(f, None)
                for name, value in partial.items():
                    checksums[name] = sw.add_checksums(checksums.get(name, 0), value)
                for frame in frames:
                    entries, gaps, values = sw._read_frame(f.fileno(), frame, tensors, None)
                    j = k = 0
                    for name, count in entries:
                        dtype = _dtype(tensors, name)
                        indexes = (gaps[j : j + count].astype(np.int64) + 1).cumsum() - 1
                        if count and (np.any(gaps[j : j + count] < 0) or indexes[-1] >= math.prod(tensors[name][0])):
                            raise ValueError("Invalid sparse index")
                        end = k + count * dtype.itemsize
                        raw = values[k:end].view(dtype)
                        i = 0
                        while i < count:
                            offset = int(indexes[i]) // WINDOW * WINDOW
                            stop = int(np.searchsorted(indexes, offset + WINDOW))
                            windows[name, offset].append((spool.tell(), stop - i))
                            spool.write((indexes[i:stop] - offset).astype("<i4"))
                            spool.write(raw[i:stop])
                            i = stop
                        j += count
                        k = end
                    if j != gaps.size or k != values.size:
                        raise ValueError("Invalid sparse payload lengths")
        if total != marker["bytes"]:
            raise ValueError("Incomplete sparse rank")
    return checksums


def compact(previous: Path | None, source: Path, dest: Path, base: int):
    """Sum raw bit differences with modular arithmetic. Each output index occurs once."""
    delta = dest / sw.DELTA_DIR
    delta.mkdir(parents=True)
    manifest = sw.read_manifest(source)
    tensors = manifest["tensors"]
    parts = size = 0
    entries, gaps, values = [], [], []

    with tempfile.TemporaryFile(dir=dest) as spool:
        windows = defaultdict(list)
        if previous is not None:
            old = sw.read_manifest(previous)
            if old["step"] != manifest["base_step"] or old["base_step"] != base:
                raise ValueError("Patch chain mismatch")
            _spill(previous, tensors, spool, windows)
        elif manifest["base_step"] != base:
            raise ValueError("Missing intermediate delta")
        sums = _spill(source, tensors, spool, windows)
        spool.flush()

        def flush():
            nonlocal parts, size
            path = delta / sw.rank_part(0, parts)
            size += sw.write_rank_file(
                path,
                entries,
                np.concatenate(gaps) if gaps else np.empty(0, np.int32),
                np.concatenate(values) if values else np.empty(0, np.uint8),
                tensors,
                sums if parts == 0 else {},
            )
            _sync(path)
            parts += 1
            entries.clear()
            gaps.clear()
            values.clear()

        pending = 0
        for (name, offset), pieces in sorted(windows.items()):
            dtype = _dtype(tensors, name)
            diff = np.zeros(min(WINDOW, math.prod(tensors[name][0]) - offset), dtype)
            for position, count in pieces:
                spool.seek(position)
                indexes = np.frombuffer(spool.read(4 * count), "<i4")
                diff[indexes] += np.frombuffer(spool.read(dtype.itemsize * count), dtype)
            indexes = np.flatnonzero(diff)
            if not len(indexes):
                continue
            changes = diff[indexes]
            encoded = (changes << 1) ^ (changes >> (8 * dtype.itemsize - 1))
            entries.append((name, len(indexes)))
            gaps.append((np.diff(indexes + offset, prepend=-1) - 1).astype(np.int32))
            values.append(encoded.view(np.uint8))
            pending += len(indexes)
            if pending >= WINDOW:
                flush()
                pending = 0
        if entries or not parts:
            flush()
    _publish(delta / sw.rank_parts_marker(0), dict(parts=parts, bytes=size))
    _publish(delta / sw.MANIFEST, dict(manifest, ranks=1, base_step=base))
    _sync_dir(dest)
    return size


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(src, dst)
    _sync(Path(dst))


def save_anchor(source, ckpt):
    """DCP is a training checkpoint. Retain its inference-layout counterpart alongside it."""
    if not (ckpt / "trainer" / ".metadata").is_file() or not sw.anchor_complete(source):
        raise ValueError("Incomplete checkpoint or inference anchor")
    name = "rollout-" + uuid.uuid4().hex
    directory = ckpt / name
    directory.mkdir()
    files = list(source.glob("model-rank*.safetensors"))
    ranks = int((source / "anchor_rank0.done").read_text())
    for rank in range(ranks):
        if not (source / sw.anchor_checksums_file(rank)).is_file():
            raise ValueError("Incomplete inference checksums")
    if not files:
        raise ValueError("No inference shards")
    for path in files + list(source.glob("anchor_rank*")):
        _link_or_copy(path, directory / path.name)
    _sync_dir(directory)
    _sync_dir(ckpt)
    return directory


def advance(root, source, checkpoint=None):
    """Publish an immutable generation, then retire the old local patch."""
    step = int(source.name.removeprefix("step_"))
    if not (source / ".finished").is_file():
        raise ValueError("Uncommitted weight version")
    current = root / "current.json"
    old = json.loads(current.read_text()) if current.exists() else None
    manifest = sw.read_manifest(source) if (source / sw.DELTA_DIR / sw.MANIFEST).exists() else None
    if manifest and manifest["step"] != step:
        raise ValueError("Wrong broadcast version")
    token = uuid.uuid4().hex
    head = dict(version=step, base=step, checkpoint=None, anchor="boot", patch=None, bytes=0, token=token)
    if checkpoint is not None:
        if checkpoint.name != source.name:
            raise ValueError("Checkpoint version mismatch")
        head.update(checkpoint=str(checkpoint), anchor=str(save_anchor(source, checkpoint)))
    elif manifest is None:
        if not sw.anchor_complete(source):
            raise ValueError("Missing initial inference checkpoint")
        head.update(anchor=str(source))
    elif manifest["base_step"] is not None:
        if not old or old["version"] != manifest["base_step"] or step <= old["version"]:
            raise ValueError("Non-contiguous broadcast chain")
        dest = root / token / source.name
        previous = root / old["patch"] if old["patch"] else None
        try:
            size = compact(previous, source, dest, old["base"])
        except Exception:
            shutil.rmtree(dest.parent, ignore_errors=True)
            raise
        _sync_dir(dest.parent)
        head.update(
            base=old["base"],
            checkpoint=old["checkpoint"],
            anchor=old["anchor"],
            patch=str(dest.relative_to(root)),
            bytes=size,
        )
    elif step != 0:
        raise ValueError("Only step zero can use boot weights")
    _publish(current, head)
    _publish(source / ".rejoin.json", {k: v for k, v in head.items() if k != "patch"})
    if old and old["patch"]:
        shutil.rmtree(root / old["token"])
    return head


def offer(root, source, head):
    """Only copy the local aggregate onto the shared filesystem on a cache miss."""
    if not head["patch"] or not (source / ".want-patch").is_file():
        return
    dest = source / (".rejoin-" + head["token"])
    if dest.exists():
        return
    tmp = source / (".export-" + uuid.uuid4().hex)
    shutil.copytree(root / head["token"], tmp, copy_function=_link_or_copy)
    _sync_dir(tmp / source.name / sw.DELTA_DIR)
    _sync_dir(tmp / source.name)
    _sync_dir(tmp)
    tmp.rename(dest)
    _sync_dir(source)


def recovery_plan(source: Path, timeout=5.0):
    """Called only on TP leader and only if the previous policy is missing."""
    try:
        head = json.loads((source / ".rejoin.json").read_text())
        if head["version"] != int(source.name[5:]) or head["base"] >= head["version"]:
            return None
        if head["anchor"] != "boot" and not sw.anchor_complete(Path(head["anchor"])):
            return None
        token = head["token"]
        dest = source / (".rejoin-" + token) / source.name
        relay = os.getenv("PRL_WEIGHT_RELAY_CONFIG")
        if relay and json.loads(Path(relay).read_text()).get("patch_dir"):
            # Resolve the token on the trainer host. No GPFS copy of the patch.
            return head["anchor"], str(dest)
        (source / ".want-patch").touch()
        deadline = time.monotonic() + timeout
        while not dest.is_dir():
            if time.monotonic() >= deadline:
                return None
            sw.revalidate(source)
            time.sleep(0.05)
        manifest = sw.read_manifest(dest)
        if manifest["step"] != head["version"] or manifest["base_step"] != head["base"]:
            raise ValueError("Recovery version mismatch")
        return head["anchor"], str(dest)
    except FileNotFoundError:
        # Ordinary broadcast replay remains available during rollover.
        return None


def _worker(root, timeout):
    import select

    with (root / "owner.lock").open("a") as owner:
        # The prior CPU process can still be draining the committed prefix
        # when a failed trainer rank has already been replaced.
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not int(os.getenv("PRL_TRAINER_ATTEMPT", "0")) or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        parent = int(os.environ.get("PRL_PATCH_PARENT", os.getppid()))
        head = source = None
        buf = b""
        while True:
            if source is not None and head is not None:
                offer(root, source, head)
            if not select.select([0], [], [], 0.1)[0]:
                continue
            data = os.read(0, 65536)
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                item = json.loads(line)
                source = Path(item["source"])
                ckpt = None
                if item["checkpoint"]:
                    deadline = time.monotonic() + timeout
                    marker = source / ".checkpoint-ready"
                    while not marker.exists() or not sw.anchor_complete(source):
                        if os.getppid() != parent:
                            return
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"Missing checkpoint or anchor for {source}")
                        time.sleep(0.1)
                    ckpt = Path(json.loads(marker.read_text()))
                head = advance(root, source, ckpt)
                _publish(
                    root / "processed.json", dict(session=item["session"], version=head["version"], base=head["base"])
                )
                offer(root, source, head)


class PatchWriter:
    """Only trainer rank zero submits finished versions. No tensors cross the pipe."""

    def __init__(self, root, timeout):
        self.root = Path(root)
        if not self.root.is_absolute():
            raise ValueError("Use a private absolute PRL_ROLLOUT_PATCH_DIR for this run")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.session = uuid.uuid4().hex
        self.timeout = timeout
        env = dict(
            os.environ,
            PRL_PATCH_PARENT=str(os.getpid()),
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "prime_rl.transports.r3p2p.rollout_patch", str(self.root), str(timeout)],
            stdin=subprocess.PIPE,
            env=env,
        )

    def publish(self, source, checkpoint):
        if self.proc.poll() is not None:
            raise RuntimeError("Weight patch process exited unexpectedly")
        item = dict(session=self.session, source=str(source.resolve()), checkpoint=checkpoint)
        self.proc.stdin.write(json.dumps(item).encode() + b"\n")
        self.proc.stdin.flush()

    def watermark(self):
        path = self.root / "processed.json"
        if path.exists():
            item = json.loads(path.read_text())
            if item["session"] == self.session:
                return item["base"]
        return -1

    @staticmethod
    def checkpoint(source, ckpt):
        if not (ckpt / "trainer" / ".metadata").exists():
            raise ValueError("Training checkpoint has not committed")
        _publish(source / ".checkpoint-ready", str(ckpt.resolve()))

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=self.timeout):
            raise RuntimeError("Weight patch process failed")


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), float(sys.argv[2]))
