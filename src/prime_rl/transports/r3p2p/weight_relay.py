"""Pull committed policy artifacts from the trainer or a verified rollout cache.

The shared directory carries signed metadata. Chunk bytes use the existing
Mooncake Transfer Engine pool. Each deployment runs its own independent daemon.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import socket
import socketserver
import threading
import time
import uuid
from bisect import bisect_right
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import numpy as np

from .artifacts import Bundle
from .control import _recv, _send
from .routing import Link
from .transport import Pool, Region


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Directory:
    def __init__(self, config):
        self.cfg = config
        self.root = Path(config["registry"])
        self.key = Path(config["secret_file"]).read_bytes()
        self.source = config["source"]
        self.sites = config["ranks"]
        self.timeout = float(config.get("timeout_s", 20))
        if (
            len(self.key) < 16
            or self.source not in self.sites
            or any(not re.fullmatch("[A-Za-z0-9_-]+", name) for name in self.sites)
        ):
            raise ValueError("Invalid weight relay configuration")
        self.roots = {name: Path(config[name]).resolve() for name in ("broadcast_dir", "checkpoint_dir")}

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        temp = path.with_name("." + uuid.uuid4().hex)
        raw = _encode(value)
        with temp.open("xb") as f:
            f.write(hmac.digest(self.key, raw, "sha256") + raw)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
        _sync_dir(path.parent)

    def read(self, name):
        raw = (self.root / name).read_bytes()
        if not hmac.compare_digest(raw[:32], hmac.digest(self.key, raw[32:], "sha256")):
            raise ValueError("Invalid weight directory signature")
        return json.loads(raw[32:])

    def request(self, path, mode):
        for root, directory in self.roots.items():
            if (full := Path(path).resolve()).is_relative_to(directory):
                return dict(root=root, path=full.relative_to(directory).as_posix(), mode=mode)
        raise ValueError("Weight path outside configured checkpoint or broadcast directory")

    def resolve(self, request):
        root = self.roots[request["root"]]
        name = request["path"]
        pattern = (
            r"step_\d+(?:/\.rejoin-[0-9a-f]+/step_\d+)?"
            if request["root"] == "broadcast_dir"
            else r"step_\d+/rollout-[0-9a-f]+"
        )
        if not re.fullmatch(pattern, name) or request["mode"] not in ("delta", "anchor"):
            raise ValueError("Invalid weight request")
        path = root / name
        if path.resolve() != path:
            raise ValueError("Unsafe weight path")
        return path

    def connect(self, site, timeout=None):
        endpoint = self.read("nodes/" + site)
        return socket.create_connection((endpoint["ip"], endpoint["port"]), timeout or self.timeout)

    def call(self, site, op, **kwargs):
        timeout = self.cfg.get("pull_timeout_s", 1800) if op in ("pull", "describe") else self.timeout
        with self.connect(site, timeout) as conn:
            _send(conn, self.key, dict(op=op, **kwargs))
            response = _recv(conn, self.key)
            if "error" in response:
                raise RuntimeError(response["error"])
            return response


def _files(path, mode):
    # Never include temporary files, request markers or a concurrently written anchor in a delta.
    result = []
    delta = path / "delta"
    if (delta / "manifest.json").is_file():
        result += sorted(
            q
            for q in delta.iterdir()
            if q.name == "manifest.json" or re.fullmatch(r"rank_\d+(?:_\d+\.safetensors|\.parts)", q.name)
        )
    elif mode == "delta":
        raise ValueError("Missing delta manifest")
    if mode == "anchor":
        from prime_rl.utils.sparse_weights import anchor_complete

        if not anchor_complete(path):
            raise ValueError("Incomplete inference anchor")
        result += sorted(path.glob("model-rank*.safetensors"))
        result += sorted(path.glob("anchor_rank*.done"))
        result += sorted(path.glob("anchor_rank*.checksums"))
    if not result or any(not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(path) for p in result):
        raise ValueError("Missing or invalid artifact files")
    return [(str(p.relative_to(path)), p.stat().st_size, None) for p in result]


def _ranges(manifest):
    total = sum(size for _, size, _ in manifest["files"])
    for index, offset in enumerate(range(0, total, manifest["chunk"])):
        yield index, offset, min(manifest["chunk"], total - offset)


class ChunkFiles:
    """Jump directly to the first file of a chunk without scanning all preceding files."""

    def __init__(self, path, manifest, receiving=False):
        self.path = path
        self.files = manifest["files"]
        self.ends = list(accumulate(size for _, size, _ in self.files))
        self.receiving = receiving

    def copy(self, offset, data):
        first = bisect_right(self.ends, offset)
        last = bisect_right(self.ends, offset + data.nbytes - 1)
        bundle = Bundle(self.path, self.files[first : last + 1], False)
        bundle.receiving = self.receiving
        bundle.copy(offset - (self.ends[first - 1] if first else 0), data)


def _read(bundle, offset, size):
    array = np.empty(size, dtype=np.uint8)
    bundle.copy(offset, array)
    return array


class WeightRelay(Directory):
    def __init__(self, config, site, ip):
        super().__init__(config)
        self.site = site
        self.ip = ip
        rank = self.sites[site]
        self.local = Path(rank["cache"]).resolve()
        self.local.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.owner = (self.local / ".owner").open("a")
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.chunk = int(config.get("chunk_bytes", 8 << 20))
        self.capacity = int(rank["capacity"]) - int(rank.get("occupied", 0))
        if self.chunk <= 0 or self.capacity < 2 * self.chunk:
            raise ValueError("Reserve one upload and one download buffer per site")
        self.workers = min(int(config.get("workers", 4)), self.capacity // self.chunk // 2)
        if self.workers < 1:
            raise ValueError("Invalid worker count")
        self.pool = Pool(
            site, ip, self.capacity, rank.get("protocol", "tcp"), peer_protocols=rank.get("peer_protocols")
        )
        self.links = {edge.src: edge for edge in (Link(**v) for v in config["links"]) if edge.dst == site}
        self.uploads = threading.BoundedSemaphore(self.workers)
        self.lock = threading.Lock()
        self.paths = threading.Lock()
        self.epoch = uuid.uuid4().hex
        self.metrics = Counter()
        self.reserved = Counter()
        self.cooldown = {}
        self.next_sweep = 0

    def _sweep(self):
        # Retire local copies only after the run has removed the upstream
        # broadcast/checkpoint. Retain an additional grace period for TP readers.
        if time.monotonic() < self.next_sweep:
            return
        self.next_sweep = time.monotonic() + 60
        for entry in self.local.glob("*.ref"):
            request = json.loads(entry.read_text())
            origin = self.resolve(request)
            if "/.rejoin-" in request["path"]:
                origin = origin.parent.parent
            stale = entry.with_suffix(".stale")
            if origin.is_dir():
                stale.unlink(missing_ok=True)
                continue
            if not stale.exists():
                stale.touch()
            elif time.time() - stale.stat().st_mtime > self.cfg.get("cache_grace_s", 1800):
                identity = entry.stem
                (self.root / "ready" / identity / self.site).unlink(missing_ok=True)
                for path in (self.local / identity, self.local / (identity + ".partial")):
                    if path.is_dir():
                        shutil.rmtree(path)
                (self.local / (identity + ".received")).unlink(missing_ok=True)
                entry.unlink()
                stale.unlink()

    def _track(self, identity, request):
        self._sweep()
        ref = self.local / (identity + ".ref")
        if not ref.exists():
            tmp = ref.with_suffix(".new")
            tmp.write_bytes(_encode(request))
            tmp.replace(ref)

    def describe(self, request):
        if self.site != self.source:
            raise ValueError("Only the trainer may publish manifests")
        name = _digest(_encode(request))
        with self.paths:
            path = self.resolve(request)
            if request["root"] == "broadcast_dir":
                step = self.roots["broadcast_dir"] / Path(request["path"]).parts[0]
                if not (step / ".finished").is_file():
                    raise ValueError("Uncommitted broadcast")
            elif not (path.parent / "trainer/.metadata").is_file():
                raise ValueError("Uncommitted DCP")
            try:
                return self.read("catalog/" + name)
            except FileNotFoundError:
                pass
            path = self._source_path(request)
            manifest = dict(request=request, files=_files(path, request["mode"]), chunk=self.chunk)
            bundle = ChunkFiles(path, manifest)
            manifest["hashes"] = [_digest(_read(bundle, off, size)) for _, off, size in _ranges(manifest)]
            identity = _digest(_encode(manifest))
            self.write("manifests/" + identity, manifest)
            self.write("catalog/" + name, dict(identity=identity))
            return dict(identity=identity)

    @lru_cache(maxsize=8)
    def _manifest(self, identity):
        if not re.fullmatch("[a-f0-9]{64}", identity):
            raise ValueError("Invalid artifact identity")
        manifest = self.read("manifests/" + identity)
        if _digest(_encode(manifest)) != identity or manifest["chunk"] != self.chunk:
            raise ValueError("Mismatched artifact manifest")
        return manifest

    @lru_cache(maxsize=8)
    def _reader(self, identity):
        manifest = self._manifest(identity)
        path = self._source_path(manifest["request"]) if self.site == self.source else self.local / identity
        return ChunkFiles(path, manifest)

    def _source_path(self, request):
        path = self.resolve(request)
        if self.cfg.get("patch_dir") and "/.rejoin-" in request["path"]:
            # A virtual path identifies a trainer-local patch. Only the committed
            # token is eligible. Holding hard links pins it across local rollover.
            step = path.parent.parent
            token = path.parent.name.removeprefix(".rejoin-")
            frozen = self.local / ("pin-" + token)
            if frozen.is_dir():
                return frozen
            head = json.loads((step / ".rejoin.json").read_text())
            if head["token"] != token or path.name != step.name or request["mode"] != "delta":
                raise ValueError("Expired weight patch")
            src = Path(self.cfg["patch_dir"]) / token / path.name
            manifest = json.loads((src / "delta/manifest.json").read_text())
            if manifest["step"] != head["version"] or manifest["base_step"] != head["base"]:
                raise ValueError("Unexpected patch base")
            self._track(frozen.name, request)
            staging = self.local / (".pin-" + uuid.uuid4().hex)
            try:
                shutil.copytree(src, staging, copy_function=os.link)
                staging.rename(frozen)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
            return frozen
        return path

    def serve_chunk(self, conn, identity, index):
        manifest = self._manifest(identity)
        if not 0 <= index < len(manifest["hashes"]):
            raise ValueError("Invalid chunk")
        reader = self._reader(identity)
        if not self.uploads.acquire(timeout=self.timeout / 2):
            raise BufferError("No free upload slot")
        try:
            offset = index * self.chunk
            size = min(self.chunk, reader.ends[-1] - offset)
            data = _read(reader, offset, size)
            if _digest(data) != manifest["hashes"][index]:
                raise ValueError("Changed or corrupt source chunk")
            key, region = self.pool.keep(data)
            # The source stays pinned through the reader's completion fence. On an
            # ambiguous transport loss quarantine the slot until daemon replacement.
            _send(conn, self.key, dict(region=asdict(region), identity=identity, index=index))
            if _recv(conn, self.key) != dict(done=key_id(identity, index)):
                raise RuntimeError("Missing read completion")
            self.pool.release(key)
        finally:
            self.uploads.release()

    def _fetch(self, site, identity, index, size):
        data = np.empty(size, dtype=np.uint8)
        with self.connect(site) as conn:
            _send(conn, self.key, dict(op="read", identity=identity, index=index))
            result = _recv(conn, self.key)
            if result.get("identity") != identity or result.get("index") != index:
                raise RuntimeError(result.get("error", "Invalid chunk response"))
            source = Region(**result["region"])
            if source.site != site or source.size != size:
                raise ValueError("Invalid source descriptor")
            key, target = self.pool.keep(data)
            # As in Pool.read_into, an unsuccessful READ is never allowed to
            # write to a reused allocation. Leave that registration quarantined.
            self.pool.read_into(target, [source])
            self.pool.release(key)
            _send(conn, self.key, dict(done=key_id(identity, index)))
        return data

    def _sources(self, identity):
        available = {self.source}
        for receipt in (self.root / "ready" / identity).glob("*"):
            if receipt.name not in self.links or receipt.name == self.site:
                continue
            try:
                if self.read(receipt.relative_to(self.root))["epoch"] == self.read("nodes/" + receipt.name)["epoch"]:
                    available.add(receipt.name)
            except (FileNotFoundError, ValueError, KeyError):
                continue
        return available.intersection(self.links)

    def obtain(self, identity, index, size, digest):
        failed = set()
        while choices := self._sources(identity) - failed:
            with self.lock:
                now = time.monotonic()

                # Select among complete replicas only. Reservations charge other
                # in-flight chunks on this receiving host to the same link.
                def eta(site):
                    return self.links[site].finish(
                        now, max(now, self.cooldown.get(site, 0)), size + self.reserved[site]
                    )[1], site

                site = min(choices, key=eta)
                self.reserved[site] += size
            try:
                data = self._fetch(site, identity, index, size)
                if _digest(data) != digest:
                    raise ValueError("Bad chunk digest")
                with self.lock:
                    self.metrics[site] += size
                return data
            except (OSError, EOFError, RuntimeError, ValueError, KeyError, BufferError) as exc:
                failed.add(site)
                with self.lock:
                    self.cooldown[site] = time.monotonic() + 5
                    self.metrics["failed_reads"] += 1
                last = exc
            finally:
                with self.lock:
                    self.reserved[site] -= size
        if failed:
            raise RuntimeError(f"No healthy source for chunk {index}") from last
        raise ValueError(f"No inbound link to {self.site}")

    def pull(self, request):
        if self.site == self.source:
            raise ValueError("Trainer cannot be a rollout target")
        self.resolve(request)
        with self.paths:
            try:
                entry = self.read("catalog/" + _digest(_encode(request)))
            except FileNotFoundError:
                entry = self.call(self.source, "describe", request=request)
            identity = entry["identity"]
            manifest = self._manifest(identity)
            if manifest["request"] != request:
                raise ValueError("Wrong artifact")
            dest = self.local / identity
            self._track(identity, request)
            marker = f"ready/{identity}/{self.site}"
            if dest.exists():
                try:
                    current = self.read(marker)["epoch"] == self.epoch
                except FileNotFoundError:
                    current = False
                if current:
                    return dict(directory=str(dest), identity=identity, metrics=dict(self.metrics))
                # Revalidate a previous process's cache before advertising it.
                # Keep healthy chunks even if one file was torn or lost.
                bundle = ChunkFiles(dest, manifest)
                good = []
                for i, offset, size in _ranges(manifest):
                    try:
                        if _digest(_read(bundle, offset, size)) == manifest["hashes"][i]:
                            good.append(i)
                    except OSError:
                        continue
                if len(good) != len(manifest["hashes"]):
                    journal = self.local / (identity + ".received")
                    journal.write_text("".join(f"{i}\n" for i in good))
                    dest.rename(self.local / (identity + ".partial"))
            if not dest.exists():
                self._stage(identity, manifest, dest)
            self.write(marker, dict(epoch=self.epoch))
            return dict(directory=str(dest), identity=identity, metrics=dict(self.metrics))

    def _stage(self, identity, manifest, dest):
        tmp = self.local / (identity + ".partial")
        journal = self.local / (identity + ".received")
        if not tmp.exists():
            tmp.mkdir()
        for name, size, _ in manifest["files"]:
            path = tmp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as f:
                    f.truncate(size)
            if path.stat().st_size != size:
                # Interrupted writes are eligible only after digest verification below.
                with path.open("r+b") as f:
                    f.truncate(size)
        src = ChunkFiles(tmp, manifest)
        dst = ChunkFiles(tmp, manifest, True)
        completed = set(journal.read_text().splitlines()) if journal.exists() else set()

        def receive(part):
            index, offset, size = part
            digest = manifest["hashes"][index]
            # Recheck every retained entry after a crash, including a torn
            # final journal write. File data can reach disk after the bitmap.
            if str(index) in completed and _digest(_read(src, offset, size)) == digest:
                with self.lock:
                    self.metrics["reused_bytes"] += size
                return
            dst.copy(offset, self.obtain(identity, index, size, digest))
            with self.lock, journal.open("a") as log:
                log.write(f"{index}\n")
                log.flush()
                os.fsync(log.fileno())

        with ThreadPoolExecutor(self.workers) as workers:
            # Keep only one window of work in memory. Stop issuing reads on the
            # first failed window instead of queuing an entire model on a dead link.
            pending = deque()
            for part in _ranges(manifest):
                if len(pending) == self.workers:
                    pending.popleft().result()
                pending.append(workers.submit(receive, part))
            for future in pending:
                future.result()
        for name, _, _ in manifest["files"]:
            with (tmp / name).open("rb") as file:
                os.fsync(file.fileno())
        if (tmp / "delta").is_dir():
            _sync_dir(tmp / "delta")
        _sync_dir(tmp)
        tmp.rename(dest)
        _sync_dir(self.local)
        journal.unlink(missing_ok=True)

    def server(self):
        relay = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                sock = self.request
                sock.settimeout(relay.timeout)
                try:
                    item = _recv(sock, relay.key)
                    op = item.pop("op")
                    if op == "read":
                        relay.serve_chunk(sock, **item)
                        return
                    if op == "describe":
                        result = relay.describe(**item)
                    elif op == "pull":
                        result = relay.pull(**item)
                    else:
                        raise ValueError("Unknown request")
                    _send(sock, relay.key, result)
                except Exception as exc:
                    try:
                        _send(sock, relay.key, dict(error=str(exc)))
                    except OSError:
                        pass

        server = socketserver.ThreadingTCPServer((self.ip, 0), Handler)
        server.daemon_threads = True
        self.write("nodes/" + self.site, dict(ip=self.ip, port=server.server_address[1], epoch=self.epoch))
        return server


def key_id(identity, index):
    return f"{identity}:{index}"


def localize_plan(plan):
    """Use the same TP leader and verified update path as ordinary filesystem pull."""
    cfg = os.getenv("PRL_WEIGHT_RELAY_CONFIG")
    if not cfg:
        return plan
    directory = Directory(json.loads(Path(cfg).read_text()))
    site = os.environ["PRL_WEIGHT_RELAY_SITE"]

    def local(path, mode):
        request = directory.request(path, mode)
        return directory.call(site, "pull", request=request)["directory"]

    result = dict(plan)
    if plan["load"] and plan["load"] != "boot":
        result["load"] = local(plan["load"], "anchor")
        if plan["index_map"] == plan["load"]:
            result["index_map"] = result["load"]
    result["deltas"] = [local(delta, "delta") for delta in plan["deltas"]]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("site")
    parser.add_argument("ip")
    args = parser.parse_args()
    relay = WeightRelay(json.loads(args.config.read_text()), args.site, args.ip)
    with relay.server() as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
