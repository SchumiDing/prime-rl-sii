"""Versioned, bounded Mooncake broadcasts for the filesystem weight consumer.

Only metadata is shared. Each target assembles the version in a private local
directory and acknowledges its digest before any target publishes the version.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import socket
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .control import _read_message, _send
from .placement import Client
from .routing import Link, Router
from .transport import Pool, Region


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def wait(path, timeout=1800):
    end = time.monotonic() + timeout
    while True:
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            if time.monotonic() >= end:
                raise TimeoutError(f"missing broadcast receipt {path}") from None
            time.sleep(0.01)


def inventory(root):
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("broadcast requires regular files")
        if path.is_file():
            with path.open("rb") as stream:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            files.append((str(path.relative_to(root)), path.stat().st_size, digest))
    if not files:
        raise ValueError("empty artifact")
    return files


class Bundle:
    """Map an interval of the concatenated version to files without an archive copy."""

    def __init__(self, root, files, receiving):
        self.root, self.files, self.receiving = root, files, receiving
        if receiving:
            root.mkdir(parents=True)
            for name, size, _ in files:
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("invalid artifact name")
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.truncate(size)

    def copy(self, offset, data):
        remaining = memoryview(data)
        for name, size, _ in self.files:
            if offset >= size:
                offset -= size
                continue
            count = min(len(remaining), size - offset)
            with (self.root / name).open("r+b" if self.receiving else "rb", buffering=0) as stream:
                stream.seek(offset)
                io = stream.write if self.receiving else stream.readinto
                if io(remaining[:count]) != count:
                    raise OSError(f"short artifact I/O on {name}")
            remaining = remaining[count:]
            if not remaining:
                return
            offset = 0
        raise ValueError("chunk exceeds artifact")


def schedule(config, total, placement=None):
    """Replay solved windows or build one earliest-arrival tree per buffer."""
    source, targets = config["source"], config["targets"]
    budgets = {r: v["capacity"] - v.get("occupied", 0) for r, v in config["ranks"].items()}
    if not targets or len(set([source, *targets])) != len(targets) + 1 or set(budgets) != {source, *targets}:
        raise ValueError("one source and distinct rollout ranks required")
    if any(v.get("occupied", 0) < 0 for v in config["ranks"].values()):
        raise ValueError("negative occupied memory")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", r) for r in budgets):
        raise ValueError("invalid rank name")
    router = Router(Link(**v) for v in config["links"])
    template = config.get("plan")
    if placement:
        block, edges = placement
        window = block
    elif template:
        block = template["chunk_bytes"]
        window = config["payload_bytes"]
        if window <= 0 or set(template["received_us"]) != set(targets):
            raise ValueError("plan and targets differ")
    else:
        block = window = config.get("block_bytes", min(budgets.values()))
    if not 0 < block <= min(budgets.values()):
        raise BufferError("chunk does not fit staging space")
    for base in range(0, total, window):
        sizes = [min(block, min(total, base + window) - i) for i in range(base, min(total, base + window), block)]
        if template:
            ops = [
                (t["start"], t["end"], t["part"], t["src"], t["dst"])
                for t in template["transfers"]
                if t["part"] < len(sizes)
            ]
        else:
            if not placement:
                edges = router.broadcast(source, targets, sizes[0], free_bytes=budgets, reserve=False, now=0).edges
            ops = [(i, i + 1, 0, a, b) for i, (a, b) in enumerate(edges)]
        arrivals = {(source, i): 0 for i in range(len(sizes))}
        for start, end, i, a, b in sorted(ops):
            if (
                (a, i) not in arrivals
                or arrivals[a, i] > start
                or end <= start
                or (b, i) in arrivals
                or b not in router.edges.get(a, {})
            ):
                raise ValueError("invalid broadcast dependencies")
            arrivals[b, i] = end
        if set(arrivals) != {(r, i) for r in budgets for i in range(len(sizes))}:
            raise ValueError("incomplete broadcast plan")
        yield base, block, sizes, ops


class Channels:
    """One authenticated duplex control connection per adjacent pair, shared across versions."""

    def __init__(self, control, config, rank, ip):
        self.sockets, self.streams = {}, {}
        if rank == config["source"]:
            write(control / "channel-key", secrets.token_hex(32))
        self.key = bytes.fromhex(wait(control / "channel-key"))
        peers = {
            r
            for edge in config["links"]
            if rank in (edge["src"], edge["dst"])
            for r in (edge["src"], edge["dst"])
            if r != rank
        }
        if not peers <= config["ranks"].keys():
            raise ValueError("unknown transfer peer")
        with socket.socket() as server:
            server.bind((ip, 0))
            server.listen(len(peers))
            server.settimeout(1800)
            write(control / f"address-{rank}", server.getsockname())
            for other in sorted(r for r in peers if r < rank):
                sock = socket.create_connection(tuple(wait(control / f"address-{other}")), timeout=120)
                self._add(other, sock)
                self.send(other, "hello", rank)
            for _ in range(sum(r > rank for r in peers)):
                sock, _ = server.accept()
                sock.settimeout(60)
                stream = sock.makefile("rb")
                tag, other = _read_message(stream, self.key)
                if tag != "hello" or other not in peers or other <= rank or other in self.sockets:
                    raise ValueError("invalid transfer peer")
                self._add(other, sock, stream)

    def _add(self, rank, sock, stream=None):
        sock.settimeout(1800)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sockets[rank] = sock
        self.streams[rank] = stream or sock.makefile("rb")

    def send(self, peer, tag, value):
        _send(self.sockets[peer], self.key, [tag, value])

    def receive(self, peer, tag):
        actual, value = _read_message(self.streams[peer], self.key)
        if actual != tag:
            raise ValueError("out-of-order weight message")
        return value

    def close(self):
        for stream in self.streams.values():
            stream.close()
        for sock in self.sockets.values():
            sock.close()


class ArtifactPeer:
    def __init__(self, config, rank, ip, control):
        self.config, self.rank, self.control = config, rank, control
        self.source = rank == config["source"]
        self.targets = config["targets"]
        spec = config["ranks"][rank]
        self.pool = Pool(
            rank,
            ip,
            spec["capacity"] - spec.get("occupied", 0),
            spec.get("protocol", "tcp"),
            peer_protocols=spec.get("peer_protocols"),
            preallocate_source=spec.get("preallocate_source", False),
        )
        self.fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        self.peak = 0
        next(schedule(config, config.get("payload_bytes", 1)))
        self.master = None
        if config.get("master"):
            if config.get("plan"):
                raise ValueError("choose either a solved plan or master broadcast")
            self.master = Client(config["master"], Path(config["secret_file"]).read_bytes(), rank, self.pool.capacity)
            write(control / f"pool-{rank}", self.master.pool)
        self.channels = Channels(control, config, rank, ip)

    def transfer(self, name, root):
        if not re.fullmatch(r"model|step_[0-9]+|probe", name):
            raise ValueError("invalid artifact namespace")
        folder = self.control / name
        if self.source:
            folder.mkdir(mode=0o700, parents=True)
            write(folder / "manifest", [self.fingerprint, inventory(root)])
        fingerprint, files = wait(folder / "manifest", timeout=86400)
        if fingerprint != self.fingerprint:
            raise ValueError("inconsistent weight configuration")
        bundle = Bundle(root, files, not self.source)
        total = sum(size for _, size, _ in files)
        placement = None
        if self.master and total:
            if self.source:
                targets = {t: wait(self.control / f"pool-{t}") for t in self.targets}
                links = [(edge["src"], edge["dst"]) for edge in self.config["links"]]
                _, _, sizes, _ = next(schedule(self.config, total))
                ticket, placement = self.master.call("broadcast", targets=targets, size=sizes[0], links=links)
                write(folder / "placement", placement)
            else:
                placement = wait(folder / "placement")
        with ThreadPoolExecutor(1) as reader:
            for base, block, sizes, ops in schedule(self.config, total, placement):
                self._window(folder, bundle, base, block, sizes, ops, reader)
        if self.pool.used:
            raise RuntimeError("leaked weight registration")
        if self.source:
            for target in self.targets:
                wait(folder / f"verified-{target}")
            if placement:
                self.master.call("release", ticket=ticket)
            write(folder / "commit", True)
        else:
            if inventory(root) != list(map(tuple, files)):
                raise ValueError(f"{name} digest mismatch")
            write(folder / f"verified-{self.rank}", True)
            wait(folder / "commit")
        return total

    def _window(self, folder, bundle, base, block, sizes, ops, reader):
        # End events precede starts at ties. Advance on real completions, never a timer.
        events = []
        sends = Counter()
        for start, end, i, a, b in ops:
            if self.rank not in (a, b):
                continue
            sends[i] += int(a == self.rank)
            events.extend([(start, 1, i, a, b), (end, 0, i, a, b)])
        held, pending = {}, {}
        for _, begin, i, a, b in sorted(events):
            offset = base + i * block
            tag = f"{folder.name}:{offset}:{b}"
            ack = tag + ".ack"
            if begin:
                if i not in held:
                    if self.pool.used + sizes[i] > self.pool.capacity:
                        raise BufferError("broadcast exceeds local staging budget")
                    data = np.empty(sizes[i], np.uint8)
                    if self.source:
                        bundle.copy(offset, data)
                    held[i] = self.pool.keep(data)
                    del data
                    self.peak = max(self.peak, self.pool.used)
                region = held[i][1]
                if a == self.rank:
                    self.channels.send(b, tag, asdict(region))
                else:
                    src = Region(**self.channels.receive(a, tag))
                    if src.site != a or src.size != sizes[i]:
                        raise ValueError("unexpected weight descriptor")
                    pending[i] = reader.submit(self.pool.read_into, region, [src])
            else:
                if a == self.rank:
                    self.channels.receive(b, ack)
                    sends[i] -= 1
                else:
                    pending.pop(i).result()
                    self.channels.send(a, ack, True)
                    bundle.copy(offset, self.pool.live[held[i][0]])
                if not sends[i]:
                    self.pool.release(held.pop(i)[0])
