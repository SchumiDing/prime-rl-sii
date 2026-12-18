"""Write-through Mooncake replay with shared indexes and shared or producer-local frames."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import itertools
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import msgspec
import numpy as np

from prime_rl.transports.batch.types import SampleBody

from .placement import Placement
from .routing import Link
from .runtime import detach
from .transport import Region


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, data):
    tmp = path.with_name("." + uuid.uuid4().hex)
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        _sync(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(data):
    return hashlib.sha256(data).digest()


def _name(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,199}", value):
        raise ValueError("invalid Mooncake storage ID")
    return value


def _alias(root, url):
    return root / ("endpoint-" + hashlib.sha256(url.encode()).hexdigest())


def resolve(root, url):
    """Resolve a retained batch's pre-restart URL to the current replica."""
    if not root or url.startswith("file://"):
        return url
    root = Path(root)
    try:
        rank = _alias(root, url).read_text()
    except FileNotFoundError:
        return url
    return (root / _name(rank) / "current").read_text()


def load_frame(root, region):
    meta = region.session
    path = (root / meta["disk"]).resolve()
    if not path.is_relative_to(root) or path.parent.name != "objects":
        raise ValueError("invalid offload object")
    with path.open("rb") as f:
        f.seek(meta["offset"])
        data = f.read(meta["size"])
    start = region.address - meta["offset"]
    if len(data) != meta["size"] or _digest(data) != meta["digest"] or not 0 <= start <= len(data) - region.size:
        raise ValueError("corrupt offloaded Mooncake frame")
    return data[start : start + region.size]


class _Snapshot:
    """Writer publisher interface. Capture the exact PP/CP frame boundaries, including Zstd."""

    def __init__(self, file):
        self.file = file
        self.blocks = []
        self.fields = []
        # Reuse encoder output until publication, bounded independently of the segment.
        self.buffers = {}

    def publish(self, data, blocks):
        offset = self.file.tell()
        raw = memoryview(data).cast("B")
        self.file.write(raw)
        field = len(self.fields)
        self.fields.append([offset, len(raw)])
        regions = []
        cursor = 0
        for pos, size, target in blocks:
            if pos != cursor or size <= 0:
                raise ValueError("incomplete offload ranges")
            cursor += size
            regions.append(Region("disk", "", len(self.blocks), size))
            if offset + len(raw) <= 64 << 20:
                self.buffers[len(self.blocks)] = raw[pos:cursor]
            self.blocks.append((offset + pos, size, target, _digest(raw[pos:cursor])))
        if cursor != len(raw):
            raise ValueError("incomplete offload field")
        return field, [], regions, regions

    def release(self, key, leases):
        # On failure the entire uncommitted object is discarded.
        pass


class Resident:
    """One reservation and the local/remote registrations backing it."""

    def __init__(self, cache, ticket, sites):
        self.cache, self.ticket, self.sites = cache, ticket, sites
        self.regions = {}
        self.local = {}
        self.remote = []

    def release(self):
        publisher = self.cache.publisher
        while self.remote:
            site, pin = self.remote[-1]
            publisher._call(site, release=pin)
            self.remote.pop()
        while self.local:
            publisher.pool.release(self.local.popitem()[1])
        if self.ticket is not None:
            self.cache.call("release", ticket=self.ticket)
            self.ticket = None


class FrameCache:
    def __init__(self, writer, cfg):
        self.publisher = writer.publisher
        pool = self.publisher.pool
        if self.publisher.peers and not pool.master:
            raise ValueError("durable remote segments require the placement master")
        self.scratch = pool.staging_bytes
        self.send_lock = threading.Lock()
        if pool.master:
            self.call = pool.master.call
        else:
            controller = Placement([Link(**edge) for edge in cfg["links"]], cfg.get("site_bytes"))
            epoch = controller.dispatch(
                "register", "local", site=pool.site, capacity=pool.capacity - self.scratch, scratch=self.scratch
            )
            self.call = lambda op, **kw: controller.dispatch(op, "local", epoch, **kw)
        self.costs = dict(
            scratch=self.scratch,
            peers=self.publisher.peers,
            disk_mib_s=cfg.get("offload_read_mib_s", 120),
            disk_latency_ms=cfg.get("offload_latency_ms", 8),
            local_hdd=bool(cfg.get("offload_local_path")),
        )

    def reserve(self, record, indexes, candidates):
        blocks = [record["blocks"][i][1:3] for i in indexes]
        offers = [(lease.ticket, size, dst) for lease, _, size, dst in candidates]
        ticket, (sites, evicted) = self.call("cache", blocks=blocks, victims=offers, **self.costs)
        for n in evicted:
            lease, i, _, _ = candidates[n]
            self.publisher.pool.release(lease.local.pop(i))
            del lease.regions[i]
            lease.sites.pop(i)
        return Resident(self, ticket, dict(zip(indexes, sites, strict=True)))

    def fill(self, resident, path, record, buffers):
        pool = self.publisher.pool
        with path.open("rb") as f:
            for i, site in resident.sites.items():
                if site is None:
                    continue
                offset, size, _, digest = record["blocks"][i]
                if buffers and i in buffers:
                    data = buffers[i]
                else:
                    f.seek(offset)
                    data = f.read(size)
                if len(data) != size or _digest(data) != digest:
                    raise ValueError("corrupt Mooncake offload during registration")
                buf = np.frombuffer(data, np.uint8).copy()
                if site == pool.site:
                    key, region = pool.keep(buf)
                    resident.local[i] = key
                else:
                    # A relay owns the only resident copy. Reserve a bounded sender slot
                    # even when all persistent source segments have been assigned.
                    with self.send_lock:
                        key, source = pool.keep(buf)
                        leases, parts = self.publisher._stage([pool.site, site, None], [source])
                        resident.remote.extend(leases)
                        pool.release(key)
                        region = parts[0]
                resident.regions[i] = asdict(region)


class DurableSamples:
    """One producer owns each durable index and protects its oldest pending sample."""

    def __init__(self, writer, cfg):
        self.writer = writer
        self.root = writer.publisher.pool.offload_path
        self.rank = "rank-" + _name(str(cfg.get("offload_rank", cfg["site"])))
        self.directory = self.root / self.rank
        self.objects = self.directory / "objects"
        self.index = self.directory / "index"
        self.index.mkdir(mode=0o700, parents=True, exist_ok=True)
        _sync(self.directory)
        _sync(self.root)
        self.owner = (self.directory / "owner.lock").open("a")
        fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        local = cfg.get("offload_local_path")
        volume = self.directory / "local-volume"
        if local:
            base = Path(local)
            if not base.is_absolute():
                raise ValueError("offload_local_path must be absolute")
            if not volume.exists():
                if any(self.index.iterdir()):
                    raise ValueError("cannot switch replay storage with outstanding samples")
                atomic(volume, uuid.uuid4().hex.encode())
            self.objects = base / self.rank / _name(volume.read_text()) / "objects"
        elif volume.exists():
            raise ValueError("restore requires the producer's original local HDD")
        self.objects.mkdir(mode=0o700, parents=True, exist_ok=True)
        _sync(self.objects.parent)
        self.lock = threading.RLock()
        self.cache = FrameCache(writer, cfg)
        self.workers = cfg.get("restore_workers", 4)
        self.records = {}
        self.resident = {}
        self.seq = 0
        self.watermark = self.directory / "committed"
        self.committed = int(self.watermark.read_text()) if self.watermark.exists() else -1
        self._recover()
        self.hdd = None
        if local:
            from .hdd import serve

            self.hdd = serve(self)

    def _save(self, key, record):
        data = msgspec.msgpack.encode(record)
        atomic(self.index / _name(key), _digest(data) + data)
        self.records[key] = record

    def _read_index(self, path):
        if path.name.startswith("."):
            path.unlink()
            return None
        data = path.read_bytes()
        if _digest(data[32:]) != data[:32]:
            raise ValueError(f"invalid replay index for {path.name}")
        rec = msgspec.msgpack.decode(data[32:])
        if rec["key"] != path.name or rec["format"] != 1:
            raise ValueError("incompatible replay index")
        obj = self.objects / _name(rec["object"])
        if obj.stat().st_size != sum(size for _, size in rec["fields"]):
            raise ValueError(f"truncated replay object for {path.name}")
        return rec

    def _recover(self):
        referenced = set()
        with ThreadPoolExecutor(self.workers, thread_name_prefix="mc-index") as executor:
            for rec in executor.map(self._read_index, self.index.iterdir()):
                if rec is None:
                    continue
                referenced.add(rec["object"])
                self.records[rec["key"]] = rec
                self.seq = max(self.seq, rec["sequence"])
        # A crash before index publication or after a committed unlink leaves an orphan.
        for path in self.objects.iterdir():
            if path.name not in referenced:
                path.unlink()
        self._prune()
        self.records = dict(sorted(self.records.items(), key=lambda item: item[1]["sequence"]))
        # Reserve in original publication order, then rebuild independent registrations in parallel.
        jobs = []
        with ThreadPoolExecutor(self.workers, thread_name_prefix="mc-restore") as executor:
            for key, record in self.records.items():
                if record["step"] is None:
                    if record["state"] == "fetched":
                        self._save(key, dict(record, state="claimed"))
                    jobs.append(executor.submit(self._fill, key, self._reserve(key)))
            for job in jobs:
                job.result()

    def bind(self, url):
        alias = _alias(self.root, url)
        if alias.exists() and alias.read_text() != self.rank:
            raise RuntimeError("offload endpoint belongs to another rank")
        atomic(self.directory / "current", url.encode())
        atomic(alias, self.rank.encode())

    def _victims(self, key):
        # The oldest live sample has priority. Claimed descriptors cannot move.
        oldest = next((k for k, r in self.records.items() if r["state"] == "live"), None)
        for other in reversed(self.resident):
            prev = self.records[other]
            if other in (key, oldest) or prev["state"] != "live":
                continue
            for lease in self.resident[other]:
                for i in lease.local:
                    _, size, dst, _ = prev["blocks"][i]
                    yield lease, i, size, dst

    def _reserve(self, key, *, rebalance=False):
        record = self.records[key]
        used = set()
        for lease in self.resident.get(key, []):
            used.update(lease.regions)
        candidates = list(itertools.islice(self._victims(key), 4096)) if rebalance else []
        return self.cache.reserve(record, [i for i in range(len(record["blocks"])) if i not in used], candidates)

    def _fill(self, key, lease, buffers=None):
        if not any(site is not None for site in lease.sites.values()):
            lease.release()
            return False
        record = self.records[key]
        try:
            self.cache.fill(lease, self.objects / record["object"], record, buffers)
        except (ValueError, BufferError):
            lease.release()
            raise
        self.resident.setdefault(key, []).append(lease)
        return True

    def _unpin(self, key):
        for lease in self.resident.pop(key, []):
            lease.release()

    def _promote(self):
        for key, record in self.records.items():
            if record["state"] == "live":
                if sum(len(x.regions) for x in self.resident.get(key, [])) < len(record["blocks"]):
                    if not self._fill(key, self._reserve(key)):
                        break

    def put(self, key, blob, *, replace=False):
        _name(key)
        body = msgspec.msgpack.decode(blob, type=SampleBody)
        path = self.objects / uuid.uuid4().hex
        with self.lock:
            previous = self.records.get(key)
            if replace and previous is None:
                return False
            if previous and (not replace or previous["state"] != "live"):
                raise ValueError(f"duplicate or sealed sample {key}")
            # Publish the index last. Until then a restarted reader sees the previous generation.
            with path.open("xb") as f:
                snap = _Snapshot(f)
                encoder = copy.copy(self.writer)
                encoder.publisher = snap
                pins, manifest = encoder.put(body)
                stub = msgspec.msgpack.encode(detach(body, manifest))
                f.flush()
                os.fsync(f.fileno())
            _sync(self.objects)
            self.seq += 1
            self._save(
                key,
                dict(
                    format=1,
                    key=key,
                    object=path.name,
                    sequence=previous["sequence"] if previous else self.seq,
                    state="live",
                    step=None,
                    fields=snap.fields,
                    blocks=snap.blocks,
                    pins=pins,
                    stub=stub,
                    manifest=manifest,
                ),
            )
            if previous:
                self._unpin(key)
                (self.objects / previous["object"]).unlink()
                self._promote()
            else:
                self._fill(key, self._reserve(key, rebalance=True), snap.buffers)
            return True

    def get(self, key):
        """Return a self-contained body for scoring or the orchestrator checkpoint."""
        with self.lock:
            rec = self.records.get(key)
            if rec is None:
                return None
            data = (self.objects / rec["object"]).read_bytes()
            for offset, size, _, digest in rec["blocks"]:
                if _digest(memoryview(data)[offset : offset + size]) != digest:
                    raise ValueError(f"corrupt replay data for {key}")
            fields = {i: np.frombuffer(data, np.uint8, size, offset) for i, (offset, size) in enumerate(rec["fields"])}
            body = msgspec.msgpack.decode(rec["stub"], type=SampleBody)
            body = self.writer.restore(body, (rec["pins"], rec["manifest"]), fields)
            return msgspec.msgpack.encode(body)

    def descriptor(self, key):
        with self.lock:
            rec = self.records.get(key)
            if rec is None:
                return None
            if rec["state"] == "live":
                self._save(key, dict(rec, state="claimed"))
            regions = {}
            for lease in self.resident.get(key, []):
                regions.update(lease.regions)
            relative = rec["object"] if self.hdd else str((self.objects / rec["object"]).relative_to(self.root))

            def hydrate(value):
                if isinstance(value, dict):
                    if value.get("site") == "disk" and value.get("session") == "":
                        i = value["address"]
                        if i in regions:
                            return regions[i]
                        offset, size, _, digest = rec["blocks"][i]
                        meta = dict(disk=relative, offset=offset, size=size, digest=digest)
                        if self.hdd:
                            meta.update(owner=self.hdd.server_address, key=key, block=i)
                        return dict(site="disk", session=meta, address=offset, size=size)
                    return {k: hydrate(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [hydrate(v) for v in value]
                return value

            return msgspec.msgpack.encode((rec["stub"], hydrate(rec["manifest"])))

    def _remove(self, key):
        self._unpin(key)
        rec = self.records[key]
        (self.index / key).unlink()
        _sync(self.index)
        del self.records[key]
        (self.objects / rec["object"]).unlink()

    def discard(self, key):
        with self.lock:
            if key in self.records and self.records[key]["state"] == "live":
                self._remove(key)
                self._promote()

    def _prune(self):
        for key, rec in list(self.records.items()):
            if rec["step"] is not None and rec["step"] <= self.committed:
                self._remove(key)

    def notify(self, keys, step, committed, fetched=False):
        with self.lock:
            promote = False
            for key in dict.fromkeys(keys):
                rec = self.records.get(key)
                if rec is None:
                    if step <= self.committed:
                        continue
                    raise KeyError(f"unrecognized sample {key}")
                if rec["step"] is not None:
                    if rec["step"] != step:
                        raise ValueError("conflicting trainer acknowledgement")
                    continue
                if rec["state"] not in ("claimed", "fetched"):
                    raise ValueError("unclaimed training sample")
                if rec.get("fetched_step", step) != step:
                    raise ValueError("conflicting fetch step")
                if fetched:
                    if rec["state"] == "fetched":
                        continue
                    self._save(key, dict(rec, state="fetched", fetched_step=step))
                elif rec["state"] != "fetched":
                    raise ValueError("trainer ACK before completed fetch")
                else:
                    self._save(key, dict(rec, state="trained", step=step))
                promote |= key in self.resident
                self._unpin(key)
                if not fetched and step <= self.committed:
                    self._remove(key)
            if not fetched and committed > self.committed:
                atomic(self.watermark, str(committed).encode())
                self.committed = committed
                self._prune()
            if promote:
                self._promote()
        return True

    def close(self):
        if self.hdd:
            self.hdd.shutdown()
            self.hdd.server_close()
        with self.lock:
            for key in list(self.resident):
                self._unpin(key)
            self.owner.close()
