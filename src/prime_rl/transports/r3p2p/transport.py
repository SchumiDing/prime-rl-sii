"""Mooncake P2P pools. Control RPCs carry only descriptors, never route tensors."""

from __future__ import annotations

import bisect
import itertools
import json
import os
import secrets
import socket
import socketserver
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .control import _recv, _send


@dataclass(frozen=True)
class Region:
    site: str
    session: str | dict[str, str]
    address: int
    size: int

    def slice(self, offset, size):
        if offset < 0 or size <= 0 or offset + size > self.size:
            raise ValueError("span outside registered region")
        return Region(self.site, self.session, self.address + offset, size)


_init_lock = threading.Lock()


def _engine(ip, protocol):
    from mooncake.engine import TransferEngine

    # Earlier bindings ignore the protocol argument. Auto-discovery selects RDMA
    # if an HCA is found unless MC_FORCE_TCP is present (even if set to "0").
    with _init_lock:
        previous = os.environ.pop("MC_FORCE_TCP", None)
        hca = os.environ.pop("MC_FORCE_HCA", None)
        try:
            if protocol == "tcp":
                os.environ["MC_FORCE_TCP"] = "1"
            elif not any(Path("/dev/infiniband").glob("uverbs*")):
                raise RuntimeError("RDMA requested but no userspace verbs device is available")
            engine = TransferEngine()
            if protocol == "rdma":
                os.environ["MC_FORCE_HCA"] = "1"
                topology = json.loads(engine.get_local_topology())
                if not any(any(groups) for groups in topology.values()):
                    raise RuntimeError("Mooncake discovered no RDMA adapters")
            devices = os.getenv("PRL_MOONCAKE_RDMA_DEVICES", "") if protocol == "rdma" else ""
            if engine.initialize(ip, "P2PHANDSHAKE", protocol, devices) != 0:
                raise RuntimeError(f"Mooncake {protocol} initialization failed")
            return engine
        finally:
            os.environ.pop("MC_FORCE_TCP", None)
            os.environ.pop("MC_FORCE_HCA", None)
            if hca is not None:
                os.environ["MC_FORCE_HCA"] = hca
            if previous is not None:
                os.environ["MC_FORCE_TCP"] = previous


def endpoints(session):
    return {"tcp": session} if isinstance(session, str) else session


class SourceSlab:
    """Keep a stable memory registration across publications. Caller holds the pool lock."""

    def __init__(self, capacity):
        self.data = np.empty(capacity, dtype=np.uint8)
        self.holes = [(0, capacity)]

    def allocate(self, size):
        for i, (start, end) in enumerate(self.holes):
            if end - start >= size:
                if end - start == size:
                    self.holes.pop(i)
                else:
                    self.holes[i] = (start + size, end)
                return self.data[start : start + size]
        raise BufferError("no contiguous space in source slab")

    def release(self, data):
        start = data.ctypes.data - self.data.ctypes.data
        end = start + data.nbytes
        i = bisect.bisect_left(self.holes, (start,))
        if i and self.holes[i - 1][1] == start:
            i -= 1
            start = self.holes.pop(i)[0]
        if i < len(self.holes) and self.holes[i][0] == end:
            end = self.holes.pop(i)[1]
        self.holes.insert(i, (start, end))


class Pool:
    """Keep immutable source/staging buffers registered until all consumers acknowledge."""

    def __init__(
        self,
        site,
        ip,
        capacity,
        protocol="tcp",
        before_read=None,
        engines=1,
        cache_bytes=0,
        peer_protocols=None,
        preallocate_source=False,
    ):
        self.master = None
        self.offload_path = None
        self.ip = ip
        self.disk_secret = b""
        self.hdd_bytes = 0
        self.offload_on_evict = False
        self.staging_bytes = 0
        self.protocol = protocol
        self.peer_protocols = peer_protocols or {}
        protocols = {protocol, *self.peer_protocols.values()}
        if not protocols <= {"tcp", "rdma"} or engines < 1 or not 0 <= cache_bytes < capacity:
            raise ValueError("invalid pool protocols or limits")
        self.engines = {}
        self.registration_bytes = defaultdict(int)
        self.protocol_bytes = defaultdict(int)
        lanes = []
        for _ in range(engines):
            lane = {}
            for fabric in sorted(protocols):
                engine = _engine(ip, fabric)
                address = f"{ip}:{engine.get_rpc_port()}"
                if address in self.engines:
                    raise RuntimeError("duplicate transfer endpoint")
                self.engines[address] = engine
                lane[fabric] = address
            lanes.append(lane["tcp"] if protocols == {"tcp"} else lane)
        self.sessions = itertools.cycle(lanes)
        self.owners = {}
        self.cache_limit = cache_bytes
        self.cached = 0
        self.free = defaultdict(list)
        self.site, self.capacity = site, capacity
        self.before_read = before_read
        self.lock = threading.Lock()
        self.live = {}
        self.used = 0
        self.bytes = defaultdict(int)
        self.slab = None
        if preallocate_source:
            self.slab = SourceSlab(capacity)
            self._slab_endpoints = [item for lane in lanes for item in endpoints(lane).items()]
            self._register(self.slab.data, self._slab_endpoints)

    def _register(self, data, devices):
        registered = []
        try:
            for fabric, addr in devices:
                if self.engines[addr].register_memory(data.ctypes.data, data.nbytes) != 0:
                    raise RuntimeError(f"Mooncake {fabric} registration failed")
                registered.append((fabric, addr))
                self.registration_bytes[fabric] += data.nbytes
        except Exception:
            for fabric, addr in registered:
                self.engines[addr].unregister_memory(data.ctypes.data)
                self.registration_bytes[fabric] -= data.nbytes
            raise

    def keep(self, data):
        if not data.flags.c_contiguous or not data.nbytes or data.dtype.hasobject:
            raise ValueError("need nonempty flat numeric storage")
        with self.lock:
            session = next(self.sessions)
            region = Region(self.site, session, data.ctypes.data, data.nbytes)
            if self.used - self.cached + region.size > self.capacity:
                raise BufferError("pool capacity exceeded")
            while self.used + region.size > self.capacity:
                size = next(iter(self.free))
                group = self.free[size]
                self._release(group[-1][0])
                group.pop()
                self.cached -= size
                if not group:
                    del self.free[size]
            if self.slab is None:
                self._register(data, endpoints(session).items())
            else:
                view = self.slab.allocate(data.nbytes)
                region = Region(self.site, session, view.ctypes.data, view.nbytes)
            key = secrets.token_hex(16)
            self.owners[key] = session
            self.live[key] = data if self.slab is None else view
            self.used += region.size
        if self.slab is not None:
            try:
                np.copyto(view, data.reshape(-1).view(np.uint8))
            except BaseException:
                self.release(key)
                raise
        return key, region

    def release(self, key):
        with self.lock:
            self._release(key)

    def _unregister(self, data, devices):
        for fabric, addr in devices:
            if self.engines[addr].unregister_memory(data.ctypes.data) != 0:
                raise RuntimeError("Mooncake unregister failed")
            self.registration_bytes[fabric] -= data.nbytes

    def _release(self, key):
        data = self.live[key]
        if self.slab is not None:
            self.slab.release(data)
        else:
            self._unregister(data, endpoints(self.owners[key]).items())
        self.used -= data.nbytes
        del self.live[key], self.owners[key]

    def read_into(self, target, sources):
        if any(s.size <= 0 or s.address <= 0 for s in sources):
            raise ValueError("invalid read descriptor")
        if (
            not all(a in self.engines for a in endpoints(target.session).values())
            or sum(s.size for s in sources) != target.size
        ):
            raise ValueError("incorrect read target")
        groups = defaultdict(list)
        cursor = target.address
        for s in sources:
            fabric = self.peer_protocols.get(s.site, self.protocol)
            if fabric not in endpoints(s.session):
                raise ValueError(f"{s.site} does not expose {fabric}")
            groups[s.site, fabric, endpoints(s.session)[fabric]].append((cursor, s.address, s.size))
            cursor += s.size
        for (site, fabric, session), ops in groups.items():
            local, remote, sizes = map(list, zip(*ops))
            n = sum(sizes)
            if self.before_read:
                self.before_read(site, self.site, n)
            rc = self.engines[endpoints(target.session)[fabric]].batch_transfer_sync_read(session, local, remote, sizes)
            if rc != 0:
                # Do not reuse either buffer after an ambiguous transport failure.
                raise RuntimeError(f"Mooncake READ failed ({rc})")
            with self.lock:
                self.bytes[site] += n
                self.protocol_bytes[fabric] += n

    def read(self, sources, originals=None):
        if self.offload_path and any(isinstance(r.session, dict) and "disk" in r.session for r in sources):
            from .durable import load_frame

            parts = []
            start = 0
            for i, r in enumerate(sources):
                if not isinstance(r.session, dict) or "disk" not in r.session:
                    continue
                if i > start:
                    parts.append(self.read(sources[start:i], None if originals is None else originals[start:i]))
                if "owner" in r.session:
                    from .hdd import pull

                    parts.append(pull(self, r))
                else:
                    parts.append(load_frame(self.offload_path, r))
                    with self.lock:
                        self.bytes["disk"] += r.size
                start = i + 1
            if start < len(sources):
                parts.append(self.read(sources[start:], None if originals is None else originals[start:]))
            return b"".join(parts)
        if self.master is None:
            return self._read(sources)
        candidates = [[r] for r in sources]
        if originals is not None:
            for replicas, other in zip(candidates, originals, strict=True):
                if other.size != replicas[0].size:
                    raise ValueError("inconsistent source and staged size")
                fabric = self.peer_protocols.get(other.site, self.protocol)
                if other.site != replicas[0].site and fabric in endpoints(other.session):
                    replicas.append(other)
        ticket, choices = self.master.call("read", ranges=[(rs[0].size, [r.site for r in rs]) for rs in candidates])
        # On ambiguous TE failures both the registration and its reservation
        # remain pinned for job recovery.
        data = self._read([rs[i] for rs, i in zip(candidates, choices, strict=True)])
        self.master.call("release", ticket=ticket)
        return data

    def _read(self, sources):
        total = sum(s.size for s in sources)
        if not 0 < total <= self.capacity:
            raise BufferError("invalid read size")
        with self.lock:
            cached = self.free[total].pop() if self.free.get(total) else None
            if cached:
                self.cached -= total
                if not self.free[total]:
                    del self.free[total]
        key, target = cached or self.keep(np.empty(total, dtype=np.uint8))
        self.read_into(target, sources)
        result = self.live[key].tobytes()
        with self.lock:
            if self.cached + total <= self.cache_limit:
                self.free[total].append((key, target))
                self.cached += total
                return result
        self.release(key)
        return result

    def drain(self):
        """Unregister idle receive buffers after the last reader has joined."""
        with self.lock:
            idle = [key for group in self.free.values() for key, _ in group]
            self.free.clear()
            self.cached = 0
        for key in idle:
            self.release(key)
        with self.lock:
            if self.slab is not None and not self.live:
                self._unregister(self.slab.data, self._slab_endpoints)
                self.slab = None


def relay(address, pool, secret):
    """Optional intermediate hop for trusted peers on an isolated job network."""
    if len(secret) < 32:
        raise ValueError("use a fresh per-run relay secret")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(120)
            req = _recv(self.request, secret)
            if "release" in req:
                pool.release(req["release"])
                reply = {}
            else:
                sources = [Region(**s) for s in req["pull"]]
                size = sum(s.size for s in sources)
                if not 0 < size <= pool.capacity:
                    raise BufferError("invalid relay request")
                key, dest = pool.keep(np.empty(size, dtype=np.uint8))
                pool.read_into(dest, sources)
                reply = dict(key=key, region=asdict(dest))
            _send(self.request, secret, dict(nonce=req["nonce"], **reply))

    class Server(socketserver.ThreadingTCPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server(address, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Publisher:
    """Store a sample once, then asynchronously pull groups of chunks along common path prefixes."""

    def __init__(self, pool, router, peers, secret, workers=8):
        if peers and len(secret) < 32:
            raise ValueError("use a fresh per-run relay secret")
        self.pool, self.router, self.peers, self.secret = pool, router, peers, secret
        self.workers = ThreadPoolExecutor(workers)
        self.tickets = {}

    def _call(self, site, **request):
        nonce = secrets.token_hex(16)
        with socket.create_connection(tuple(self.peers[site]), timeout=120) as sock:
            _send(sock, self.secret, dict(nonce=nonce, **request))
            reply = _recv(sock, self.secret)
        if reply.pop("nonce") != nonce:
            raise ValueError("wrong relay acknowledgement")
        return reply

    def _stage(self, path, parts):
        leases = []
        for site in path[1:-1]:
            reply = self._call(site, pull=[asdict(r) for r in parts])
            dest = Region(**reply["region"])
            if dest.site != site or dest.size != sum(r.size for r in parts):
                raise ValueError("invalid relay descriptor")
            leases.append((site, reply["key"]))
            cursor = 0
            staged = []
            for r in parts:
                staged.append(dest.slice(cursor, r.size))
                cursor += r.size
            parts = staged
        return leases, parts

    def publish(self, data, blocks):
        """Blocks are (offset, byte count, destination site), e.g. R3, support or logits."""
        blocks = list(blocks)
        for offset, count, _ in blocks:
            if offset < 0 or count <= 0 or offset + count > data.nbytes:
                raise ValueError("block outside sample")
        if self.pool.master:
            if sum(n for _, n, _ in blocks) != data.nbytes:
                raise ValueError("placement requires a complete sample")
            ticket, paths = self.pool.master.call("write", blocks=[(n, dst) for _, n, dst in blocks], peers=self.peers)
            try:
                key, source = self.pool.keep(data)
            except Exception:
                self.pool.master.call("release", ticket=ticket)
                raise
            self.tickets[key] = ticket
        else:
            paths = [self.router.plan(self.pool.site, dst, n)[0] for _, n, dst in blocks]
            if any(hop not in self.peers for path in paths for hop in path[1:-1]):
                raise ValueError("unconfigured relay")
            key, source = self.pool.keep(data)
        plan = [(off, n, tuple(path)) for (off, n, _), path in zip(blocks, paths, strict=True)]
        original, placed, groups = [], [], defaultdict(list)
        for offset, count, path in plan:
            part = source.slice(offset, count)
            original.append(part)
            placed.append(part)
            if len(path) > 2:
                groups[path].append(len(original) - 1)
        jobs = [
            (indices, self.workers.submit(self._stage, path, [original[i] for i in indices]))
            for path, indices in groups.items()
        ]
        leases = []
        for indices, job in jobs:
            pins, parts = job.result()
            leases.extend(pins)
            for index, part in zip(indices, parts):
                placed[index] = part
        return key, leases, original, placed

    def release(self, key, leases):
        for site, pin in reversed(leases):
            self._call(site, release=pin)
        self.pool.release(key)
        if key in self.tickets:
            self.pool.master.call("release", ticket=self.tickets[key])
            del self.tickets[key]


def blocks(layout, destinations):
    if len(destinations) != len(layout.stages):
        raise ValueError("missing PP destination")
    for stage, dst in enumerate(destinations):
        for _, _, _, offset, size in layout.chunks(stage):
            yield offset, size, dst


def select(layout, regions, stage, intervals):
    chunks = [(p, i) for p in range(len(layout.stages)) for i, *_ in layout.chunks(p)]
    if len(chunks) != len(regions):
        raise ValueError("incomplete manifest")
    index = dict(zip(chunks, regions))
    return [index[p, i].slice(off, n) for p, i, off, n in layout.spans(stage, intervals)]
