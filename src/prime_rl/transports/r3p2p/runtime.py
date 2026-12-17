"""Adapt the Prime-RL sample lifetime to immutable Mooncake source and relay registrations."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import msgspec
import numpy as np

from prime_rl.transports.batch.types import MMRefs, TraceTensor

from . import tensors
from .layout import Layout, packed_ranges, zigzag
from .placement import Client
from .qos import ReadPacer, configure
from .routing import Link, Router
from .support import label_ranges, pack_support, read_support
from .transport import Pool, Publisher, Region, blocks, relay, select


def config():
    cfg = json.loads(Path(os.environ["PRL_R3_CONFIG"]).read_text())
    for field in ("offload_path", "offload_rank", "offload_local_path", "secret_file"):
        if value := os.getenv("PRL_R3_" + field.upper()):
            cfg[field] = value
    return cfg


def new_pool(cfg, *, staging=False, publishing=False):
    configure(cfg)
    rate = cfg.get("qos", {}).get("read_mib_s")
    ip = os.getenv("PRL_NODE_IP") or socket.gethostbyname(socket.gethostname())
    pool = Pool(
        cfg["site"],
        ip,
        cfg["capacity_mib"] << 20,
        cfg.get("protocol", "tcp"),
        before_read=ReadPacer(rate) if rate is not None and not staging else None,
        engines=cfg.get("engines", 1),
        cache_bytes=cfg.get("cache_mib", 0) << 20,
        peer_protocols=cfg.get("peer_protocols"),
        preallocate_source=(publishing or staging) and cfg.get("preallocate_source", False),
    )
    pool.offload_on_evict = cfg.get("offload_on_evict", False)
    if cfg.get("offload_local_path") and not cfg.get("offload_path"):
        raise ValueError("local HDD needs a shared offload_path for metadata")
    if cfg.get("offload_path"):
        if pool.offload_on_evict is not False:
            raise ValueError("durable replay requires offload_on_evict=false")
        path = Path(cfg["offload_path"])
        if not path.is_absolute():
            raise ValueError("offload_path must be an absolute, shared run directory")
        pool.offload_path = path.resolve()
        if cfg.get("secret_file"):
            pool.disk_secret = Path(cfg["secret_file"]).read_bytes()
        if cfg.get("offload_local_path") and len(pool.disk_secret) < 32:
            raise ValueError("local HDD needs a shared 32-byte secret_file")
        if publishing and (cfg.get("peers") or cfg.get("offload_local_path")):
            pool.staging_bytes = int(cfg.get("offload_staging_mib", min(64, pool.capacity / (4 << 20))) * (1 << 20))
            if not 0 < pool.staging_bytes < pool.capacity:
                raise ValueError("reserve a positive sender slot smaller than the segment")
    if cfg.get("master"):
        endpoint = cfg["peers"][pool.site] if staging else None
        pool.master = Client(
            cfg["master"],
            secret(cfg),
            pool.site,
            pool.capacity - pool.staging_bytes,
            endpoint,
            scratch=pool.staging_bytes,
        )
    return pool


def secret(cfg):
    return Path(cfg["secret_file"]).read_bytes() if cfg.get("peers") or cfg.get("master") else b""


class FrameCompressor:
    """One native context per thread, with a shared worker limit across concurrent puts."""

    def __init__(self, workers=1):
        if type(workers) is not int or workers < 1:
            raise ValueError("zstd_workers must be a positive integer")
        self.workers = workers
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="r3-zstd") if workers > 1 else None
        self.local = threading.local()

    def _group(self, raw, ranges):
        import pyzstd

        start = time.thread_time()
        if not hasattr(self.local, "encoder"):
            self.local.encoder = pyzstd.ZstdCompressor(
                {pyzstd.CParameter.compressionLevel: 1, pyzstd.CParameter.checksumFlag: 1}
            )
        encoder = self.local.encoder
        frames = [
            encoder.compress(raw[offset : offset + size], pyzstd.ZstdCompressor.FLUSH_FRAME)
            for offset, size, _ in ranges
        ]
        return frames, time.thread_time() - start

    def encode(self, data, ranges):
        start = time.thread_time()
        raw = memoryview(data).cast("B")
        ranges = list(ranges)
        worker_cpu = 0.0
        if self.pool is None or len(ranges) < 2:
            parts, _ = self._group(raw, ranges)
        else:
            # Group adjacent chunks to bound the number of futures per sample.
            stride = (len(ranges) + self.workers - 1) // self.workers
            jobs = [self.pool.submit(self._group, raw, ranges[i : i + stride]) for i in range(0, len(ranges), stride)]
            parts = []
            for job in jobs:
                frames, elapsed = job.result()
                parts.extend(frames)
                worker_cpu += elapsed
        encoded = []
        cursor = 0
        for frame, (_, _, destination) in zip(parts, ranges, strict=True):
            encoded.append((cursor, len(frame), destination))
            cursor += len(frame)
        buf = np.frombuffer(b"".join(parts), np.uint8)
        return buf, encoded, worker_cpu + time.thread_time() - start


def compress_frames(data, ranges):
    """Encode one standalone batch without starting background workers."""
    buf, encoded, _ = FrameCompressor().encode(data, ranges)
    return buf, encoded


def decode_frame(frame, expected):
    import pyzstd

    if pyzstd.get_frame_info(frame).decompressed_size != expected:
        raise ValueError("unexpected R3 frame length")
    result = pyzstd.decompress(frame)
    if len(result) != expected:
        raise ValueError("incorrect R3 output size")
    return result


class Writer:
    def __init__(self, cfg):
        self.cp, self.target = cfg["cp"], cfg["target"]
        self.stages = cfg.get("stages")
        self.codec = cfg.get("compression", "none")
        self.support_codec = cfg.get("support_compression", self.codec)
        codecs = {self.codec, self.support_codec}
        if codecs - {"none", "zstd"}:
            raise ValueError("unknown R3 compression")
        self.compressor = FrameCompressor(cfg.get("zstd_workers", 1)) if "zstd" in codecs else None
        self.compression_cpu = 0.0
        self._stats_lock = threading.Lock()
        self.chunks_per_cp = cfg.get("chunks_per_cp", 2)
        self.fields = cfg.get("field_targets", {})
        self.default_target = self.target[-1] if isinstance(self.target, list) else self.target
        self.publisher = Publisher(
            new_pool(cfg, publishing=True),
            None if cfg.get("master") else Router(Link(**edge) for edge in cfg["links"]),
            cfg.get("peers", {}),
            secret(cfg),
        )

    def _publish(self, data, ranges, codec):
        if codec == "zstd":
            data, ranges, cpu = self.compressor.encode(data, ranges)
            with self._stats_lock:
                self.compression_cpu += cpu
        key, leases, original, placed = self.publisher.publish(data, ranges)
        meta = dict(source=list(map(asdict, original)), placed=list(map(asdict, placed)), compression=codec)
        return (key, leases), meta

    def _put_routes(self, routes):
        n, layers, k = routes.shape
        stages = self.stages or [list(range(layers))]
        layout = Layout(n, layers, k, routes.dtype, self.cp, stages, self.chunks_per_cp)
        array = np.frombuffer(routes.data, dtype=routes.dtype).reshape(routes.shape)
        data = array.view(np.uint8) if stages == [list(range(layers))] else layout.pack(array)
        targets = self.target if isinstance(self.target, list) else [self.target] * len(stages)
        ranges = blocks(layout, targets)
        pin, meta = self._publish(data, ranges, self.codec)
        return pin, dict(layout=asdict(layout), **meta)

    def _tensor(self, tensor, dst, tokens=None):
        data, ranges, meta = tensors.pack_tensor(tensor, self.cp, self.chunks_per_cp, dst, tokens)
        pin, locations = self._publish(data, ranges, self.codec)
        return pin, dict(**meta, **locations)

    def revise(self, entry, body):
        """Scoring and credit update only their own columns before handing references to training."""
        pins, manifest = entry
        changes = {}
        try:
            for name in ("ref_logprobs", "advantages"):
                data = getattr(body, name)
                if data is None:
                    continue
                n = manifest["tokens"]
                tensor = TraceTensor(data, [n, 4], "uint8")
                pin, meta = self._tensor(tensor, self.fields.get(name, self.default_target), n)
                changes[name] = (pin, dict(names=[name], **meta))
        except Exception:
            self.release({name: pin for name, (pin, _) in changes.items()})
            raise
        for name, (pin, meta) in changes.items():
            previous = pins.get(name)
            pins[name] = pin
            manifest["columns"][name] = meta
            if previous is not None:
                self.publisher.release(*previous)

    def put(self, body):
        pins, manifest = {}, {}
        routes = body.routed_experts
        if routes is not None:
            pins["routed_experts"], manifest = self._put_routes(routes)
        manifest["fields"] = {}
        try:
            if (support := getattr(body, "sampler_support", None)) is not None:
                target = self.target[-1] if isinstance(self.target, list) else self.target
                dst = self.fields.get("sampler_support", target)
                data, ranges, meta = pack_support(support, self.cp, self.chunks_per_cp, dst)
                if routes is not None and routes.shape[0] != meta["tokens"]:
                    raise ValueError("sampler and routing rows differ")
                pins["sampler_support"], locations = self._publish(data, ranges, self.support_codec)
                manifest["support"] = dict(**meta, **locations)
            n = None
            if hasattr(body, "token_ids"):
                n = len(body.token_ids) // 4
                if (
                    not n
                    or (routes is not None and routes.shape[0] != n)
                    or (support is not None and meta["tokens"] != n)
                ):
                    raise ValueError("trace rows differ from token count")
                manifest.update(tokens=n, columns={})
                for key, dst, names, tensor in tensors.columns(body, self.fields, self.default_target):
                    pins[key], group = self._tensor(tensor, dst, n)
                    manifest["columns"][key] = dict(names=names, **group)
                if body.mm_refs is not None:
                    data = msgspec.msgpack.encode(body.mm_refs)
                    pins["mm_refs"], manifest["mm_refs"] = self._tensor(
                        TraceTensor(data, [len(data)], "uint8"), self.fields.get("mm_refs", self.default_target)
                    )
            for name, tensor in (getattr(body, "trace_tensors", None) or {}).items():
                if not name.isidentifier() or name in (
                    *tensors.COLUMNS,
                    "sampler_support",
                    "routed_experts",
                    "mm_refs",
                ):
                    raise ValueError(f"reserved or invalid trace tensor {name}")
                pins["trace:" + name], locations = self._tensor(tensor, self.fields.get(name, self.default_target), n)
                manifest.setdefault("tensors", {})[name] = locations
        except Exception:
            self.release(pins)
            raise
        return pins, manifest

    def release(self, pins):
        for pin in pins.values():
            self.publisher.release(*pin)

    def local_tensor(self, entry, key, meta, live=None):
        if live is None:
            live = self.publisher.pool.live
        data = live[entry[0][key][0]]
        return tensors.read_tensor(meta, [(0, meta["tokens"])], lambda *_: data, decode_frame)

    def restore_columns(self, body, entry, live=None):
        updates = {}
        for key, meta in entry[1].get("columns", {}).items():
            updates.update(tensors.unpack_columns(self.local_tensor(entry, key, meta, live), meta["names"]))
        return msgspec.structs.replace(body, **updates)

    def restore(self, body, entry, live=None):
        from prime_rl.transports.batch.types import RoutedExperts

        pins, manifest = entry
        if live is None:
            live = self.publisher.pool.live
        fields = {name: live[pins[name][0]] for name in manifest["fields"]}
        body = self.restore_columns(restore_fields(body, fields), entry, live)
        if "mm_refs" in manifest:
            mm = self.local_tensor(entry, "mm_refs", manifest["mm_refs"], live)
            body = msgspec.structs.replace(body, mm_refs=msgspec.msgpack.decode(mm.raw, type=MMRefs))
        if "tensors" in manifest:
            restored = {
                name: self.local_tensor(entry, "trace:" + name, meta, live)
                for name, meta in manifest["tensors"].items()
            }
            body = msgspec.structs.replace(body, trace_tensors=restored)
        if "support" in manifest:
            n = manifest["support"]["tokens"]
            raw = live[pins["sampler_support"][0]]
            support = read_support([n], 0, [manifest], [(0, n)], lambda *_: raw, decode_frame)
            body = msgspec.structs.replace(body, sampler_support=support)
        if "routed_experts" in pins:
            routes = RoutedExperts(*self._routes(live[pins["routed_experts"][0]], manifest))
            body = msgspec.structs.replace(body, routed_experts=routes)
        return body

    def _routes(self, data, manifest):
        layout = Layout(**manifest["layout"])
        if manifest.get("compression") == "zstd":
            frames = []
            cursor = 0
            for region, (_, expected, _) in zip(
                manifest["source"], blocks(layout, [None] * len(layout.stages)), strict=True
            ):
                end = cursor + region["size"]
                frames.append(decode_frame(data[cursor:end], expected))
                cursor = end
            data = np.frombuffer(b"".join(frames), np.uint8)
        data = data.view(layout.dtype).reshape(-1)
        shape = [layout.tokens, layout.layers, layout.topk]
        if layout.stages == [list(range(layout.layers))]:
            return data.tobytes(), shape, layout.dtype
        routes = np.empty(shape, dtype=layout.dtype)
        pos = 0
        for ids in layout.stages:
            size = layout.tokens * len(ids) * layout.topk
            routes[:, ids, :] = data[pos : pos + size].reshape(layout.tokens, len(ids), layout.topk)
            pos += size
        return routes.tobytes(), shape, layout.dtype


def detach(body, manifest):
    fields = {name: b"" if name == "logprobs" else None for name in manifest["fields"]}
    if "support" in manifest:
        fields["sampler_support"] = None
    for meta in manifest.get("columns", {}).values():
        for name in meta["names"]:
            fields[name] = b"" if name in tensors.REQUIRED else None
    return msgspec.structs.replace(body, routed_experts=None, mm_refs=None, trace_tensors=None, **fields)


def restore_fields(body, fields):
    from prime_rl.transports.batch.types import SamplerSupport

    updates = {
        name: msgspec.msgpack.decode(data, type=SamplerSupport if name == "sampler_support" else bytes)
        for name, data in fields.items()
    }
    return msgspec.structs.replace(body, **updates) if updates else body


class Reader:
    """Each CP/PP consumer independently issues only the READs for its own tensor."""

    def __init__(
        self,
        pool,
        cp_rank,
        cp_size,
        pp_rank=0,
        pp_size=1,
        order="packed",
        placement="placed",
        inflight=2,
        full_support=False,
    ):
        if order not in ("packed", "zigzag") or placement not in ("source", "placed"):
            raise ValueError("unknown R3 order or placement")
        if not 0 <= pp_rank < pp_size or not 0 <= cp_rank < cp_size:
            raise ValueError("bad parallel rank")
        self.pool, self.rank, self.cp = pool, cp_rank, cp_size
        self.pp, self.pp_size, self.order, self.placement = pp_rank, pp_size, order, placement
        if inflight < 1:
            raise ValueError("inflight must be positive")
        self.full_support = full_support
        self.inflight = inflight
        self.decode_cpu = 0.0
        self._lock = threading.Lock()
        self.read_bytes = 0
        self.field_bytes = 0

    def record_step(self, step, rank, batches):
        """Optional per-rank receipts for the two-node replay recipe."""
        if not (directory := os.getenv("PRL_R3_RECEIPTS")):
            return
        rows = []
        for batch in batches:
            routes = batch.routed_experts
            if routes is None:
                entries = len(batch.sampler_support.ids) // 4 if batch.sampler_support is not None else 0
                rows.append(dict(r3_bytes=0, support_entries=entries))
                continue
            if routes.shape[0] * (1 if batch.mm_refs else self.cp) != sum(batch.seq_lens):
                raise ValueError("missing or unsharded R3 in trainer receipt")
            rows.append(
                dict(
                    shape=routes.shape,
                    dtype=routes.dtype,
                    r3_bytes=len(routes.data),
                    sha256=hashlib.sha256(routes.data).hexdigest(),
                    longest=max(*batch.sequence_lengths[:-1], batch.sequence_lengths[-1] - batch.padding, 0),
                )
            )
        if not rows or self.read_bytes != sum(r["r3_bytes"] for r in rows):
            raise ValueError("Mooncake READ byte count does not match rank payloads")
        receipt = dict(step=step, rank=rank, cp=self.cp, cp_rank=self.rank, rows=rows)
        path = Path(directory) / f"step-{step}-rank-{rank}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt))
        tmp.replace(path)
        self.read_bytes = 0
        self.field_bytes = 0

    def fetch(self, placed, sources):
        """Stream oversized frames in bounded reads while retaining replica choices."""

        def read(batch, original):
            if self.placement == "source":
                return self.pool.read(original)
            if self.pool.master is not None:
                return self.pool.read(batch, original)
            return self.pool.read(batch)

        parts, batch, original = [], [], []
        limit = self.pool.capacity
        used = 0
        for target, source in zip(placed, sources, strict=True):
            if source.size != target.size or limit <= 0:
                raise ValueError("invalid trace region or pool size")
            offset = 0
            while offset < source.size:
                size = min(limit - used, source.size - offset)
                batch.append(target.slice(offset, size))
                original.append(source.slice(offset, size))
                used += size
                offset += size
                if used == limit:
                    parts.append(read(batch, original))
                    batch, original, used = [], [], 0
        if batch:
            parts.append(read(batch, original))
        with self._lock:
            self.field_bytes += sum(map(len, parts))
        return b"".join(parts)

    def with_fields(self, body, manifest, length=None):
        fields = {
            name: self.pool.read([Region(**part) for part in parts]) for name, parts in manifest["fields"].items()
        }
        body = restore_fields(body, fields)
        updates = {}
        for meta in manifest.get("columns", {}).values():
            n = meta["tokens"] if length is None else length
            tensor = tensors.read_tensor(meta, [(0, n)], self.fetch, decode_frame)
            updates.update(tensors.unpack_columns(tensor, meta["names"]))
        if "mm_refs" in manifest:
            meta = manifest["mm_refs"]
            mm = tensors.read_tensor(meta, [(0, meta["tokens"])], self.fetch, decode_frame)
            updates["mm_refs"] = msgspec.msgpack.decode(mm.raw, type=MMRefs)
        return msgspec.structs.replace(body, **updates) if updates else body

    def packed_tensors(self, lengths, padding, manifests):
        return tensors.packed_tensors(
            lengths, padding, manifests, self.cp, self.rank, self.order, self.fetch, decode_frame
        )

    def packed_support(self, lengths, padding, manifests):
        intervals = label_ranges(lengths, padding, self.cp, self.rank, self.order, self.full_support)
        return read_support(lengths, padding, manifests, intervals, self.fetch, decode_frame)

    def packed_vision(self, lengths, padding, manifests):
        reader = Reader(self.pool, 0, 1, self.pp, self.pp_size, placement=self.placement)
        routes = reader.packed(lengths, padding, manifests)
        with self._lock:
            self.read_bytes += len(routes[0])
        return routes

    def packed(self, lengths, padding, manifests):
        stages = next((m["layout"]["stages"] for m in manifests if "layout" in m), None)
        if stages is None and self.pp_size > 1:
            stages = config().get("stages")
        layouts = []
        for manifest in manifests:
            if "layout" in manifest:
                layouts.append(Layout(**manifest["layout"]))
            else:
                routes = manifest["inline_routes"]
                n, layers, k = routes.shape
                layouts.append(Layout(n, layers, k, routes.dtype, 1, stages or [list(range(layers))]))

        first = layouts[0]
        if (
            len(lengths) != len(layouts)
            or len(first.stages) != self.pp_size
            or any(
                (item.layers, item.topk, item.dtype, item.stages)
                != (first.layers, first.topk, first.dtype, first.stages)
                or item.tokens < length
                for item, length in zip(layouts, lengths)
            )
        ):
            raise ValueError("incompatible packed R3 layouts")
        if self.order == "zigzag":
            if padding or any(n % (2 * self.cp) for n in lengths):
                raise ValueError("zigzag requires documents independently aligned to 2*CP")
            ranges = ((doc, lo, hi) for doc, n in enumerate(lengths) for lo, hi in zigzag(n, self.cp, self.rank))
        else:
            ranges = packed_ranges(lengths, padding, self.cp, self.rank)
        sources, slices = [], []
        dynamic = self.placement == "placed" and getattr(self.pool, "master", None) is not None
        originals = []
        frames = {}
        expected_sizes = {}
        inline = False
        for doc, lo, hi in ranges:
            if "inline_routes" in manifests[doc]:
                routes = manifests[doc]["inline_routes"]
                arr = np.frombuffer(routes.data, routes.dtype).reshape(routes.shape)
                data = arr[lo:hi, first.stages[self.pp], :].tobytes()
                slices.append((None, data, len(data)))
                inline = True
                continue
            parts = [Region(**v) for v in manifests[doc][self.placement]]
            if dynamic:
                replicas = [Region(**v) for v in manifests[doc]["source"]]
            codec = manifests[doc].get("compression", "none")
            if codec == "none":
                raw = select(layouts[doc], parts, self.pp, [(lo, hi)])
                if dynamic:
                    originals.extend(select(layouts[doc], replicas, self.pp, [(lo, hi)]))
                for region in raw:
                    slices.append((len(sources), 0, region.size))
                    sources.append(region)
            elif codec == "zstd":
                layout = layouts[doc]
                chunks = {
                    (stage, i): (r, size, idx)
                    for idx, ((stage, i, size), r) in enumerate(
                        zip(
                            ((p, i, size) for p in range(len(layout.stages)) for i, _, _, _, size in layout.chunks(p)),
                            parts,
                            strict=True,
                        )
                    )
                }
                for p, i, offset, size in layout.spans(self.pp, [(lo, hi)]):
                    region, expected, idx = chunks[p, i]
                    # A whole-document frame can cover both halves of a zigzag rank.
                    if (doc, p, i) not in frames:
                        frames[doc, p, i] = len(sources)
                        expected_sizes[len(sources)] = expected
                        sources.append(region)
                        if dynamic:
                            originals.append(replicas[idx])
                    slices.append((frames[doc, p, i], offset, size))
            else:
                raise ValueError("unknown R3 compression")
        buf = b""
        if sources:
            buf = self.pool.read(sources, originals) if dynamic else self.pool.read(sources)
        if frames or inline:
            start = time.thread_time()
            cursor = 0
            stream = memoryview(buf)
            decoded = []
            for index, region in enumerate(sources):
                frame = stream[cursor : cursor + region.size]
                cursor += region.size
                if index in expected_sizes:
                    frame = memoryview(decode_frame(frame, expected_sizes[index]))
                decoded.append(frame)
            buf = b"".join(
                offset if index is None else decoded[index][offset : offset + size] for index, offset, size in slices
            )
            with self._lock:
                self.decode_cpu += time.thread_time() - start
        shape = [(sum(lengths) + padding) // self.cp, len(first.stages[self.pp]), first.topk]
        if len(buf) != np.prod(shape) * np.dtype(first.dtype).itemsize:
            raise ValueError("R3 rank slice length mismatch")
        with self._lock:
            self.read_bytes += len(buf)
        return buf, shape, first.dtype


def serve():
    cfg = config()
    pool = new_pool(cfg, staging=True)
    server = relay(tuple(cfg["peers"][pool.site]), pool, secret(cfg))
    try:
        threading.Event().wait()
    finally:
        server.shutdown()


if __name__ == "__main__":
    serve()
