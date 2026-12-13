"""Four-document fixtures and a whole-storage-chunk control for the R3 benchmark."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prime_rl.transports.r3p2p.layout import Layout, packed_ranges, zigzag
from prime_rl.transports.r3p2p.runtime import Reader
from prime_rl.transports.r3p2p.transport import Pool, Region


def lengths(count, maximum):
    # Use the same documents for CP4 and CP32. Both zigzag orders require 64-token alignment.
    if maximum % 128 or maximum < 1024 or count % 4:
        raise ValueError("four-doc mode requires a multiple of four documents and a 128-aligned maximum >= 1024")
    rng = random.Random(2026)
    return [maximum // 2, maximum, *(64 * rng.randint(maximum // 128, maximum // 64) for _ in range(count - 2))]


def routes(i, n):
    offsets = np.random.default_rng(4085 + i).integers(0, 256, (n, 40, 1), dtype=np.uint8)
    return offsets + np.arange(8, dtype=np.uint8)


def plan_groups(refs, args):
    from prime_rl.trainer.rl.planner import balanced_partition, prepare_batch
    from prime_rl.transports.batch.types import StepBatch

    """Fix the document count after publication. Global FFD need not produce four-doc rows."""
    groups = []
    for i in range(0, len(refs), 4):
        batch = StepBatch(refs[i : i + 4], trained_version=0, min_version=0)
        [[row]] = prepare_batch(
            batch.samples,
            args.tokens * 4,
            1,
            sum,
            trained_version=batch.trained_version,
            min_version=batch.min_version,
            pad_to_multiple_of=2 * args.cp,
        )
        assert len(row.samples) == 4 and not row.padding and not row.dummy
        groups.append(row)
    weights = [sum(r.num_tokens for r in row.samples) for row in groups]
    indices = balanced_partition(weights, args.dp)
    assert sorted(r.id for row in groups for r in row.samples) == sorted(r.id for r in refs)
    return [[groups[i] for i in part] for part in indices]


def reference(plans, records, args):
    """Hash independently regenerated contiguous tensors outside the timed read."""
    rows = [item for group in plans for item in group]
    cp = args.cp
    key = [[(r.id, r.num_tokens, records[r.id]["checks"]) for r in row.samples] for row in rows]
    cache_key = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    cache = Path(args.reference_cache) / f"{cache_key}.json" if args.reference_cache else None

    def row_hashes(item):
        docs = item.samples
        width = sum(ref.num_tokens for ref in docs) // cp
        hashes = [hashlib.sha256() for _ in range(cp)]
        cursor = 0
        for ref in docs:
            original = routes(int(ref.id.split("-")[-1]), ref.num_tokens)
            for chunk, expected in zip(np.split(original, 2 * cp), records[ref.id]["checks"], strict=True):
                assert hashlib.sha256(chunk).hexdigest() == expected
            end = cursor + ref.num_tokens
            for rank in range(cursor // width, (end - 1) // width + 1):
                lo = max(cursor, rank * width) - cursor
                hi = min(end, (rank + 1) * width) - cursor
                hashes[rank].update(original[lo:hi])
            cursor = end
        assert cursor == cp * width
        return [h.hexdigest() for h in hashes]

    if cache and cache.exists():
        result = json.loads(cache.read_text())
    else:
        with ThreadPoolExecutor(4) as workers:
            result = list(workers.map(row_hashes, rows))
        if cache:
            cache.parent.mkdir(exist_ok=True, parents=True)
            tmp = cache.with_suffix(f".{args.site}.tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(cache)
    for item, hashes in zip(rows, result, strict=True):
        records[item.samples[0].id]["packed_sha"] = hashes

    # Count intersecting ranges independently from the actual reader.
    totals, shared, split_rows = [], 0, 0
    whole_bytes, zigzag_bytes = [0] * cp, [0] * cp
    count = 1 if args.unchunked else args.chunks_per_cp * cp
    for item in rows:
        total = sum(ref.num_tokens for ref in item.samples)
        totals.append(total)
        width, base, previous = total // cp, 0, shared
        for ref in item.samples:
            n = ref.num_tokens
            for i in range(count):
                start, stop = i * n // count, (i + 1) * n // count
                nr_bytes = records[ref.id]["frame_bytes"][i] if args.zstd else (stop - start) * 320
                first, last = (base + start) // width, (base + stop - 1) // width
                shared += int(first != last)
                for rank in range(first, last + 1):
                    whole_bytes[rank] += nr_bytes
                parts = range(start * (2 * cp) // n, (stop - 1) * (2 * cp) // n + 1)
                for rank in {min(j, 2 * cp - 1 - j) for j in parts}:
                    zigzag_bytes[rank] += nr_bytes
            base += n
        split_rows += int(shared != previous)
    return dict(
        plan_sha256=cache_key,
        micro_batches=len(rows),
        docs_per_batch=4,
        min_batch_tokens=min(totals),
        max_batch_tokens=max(totals),
        shared_storage_chunks=shared,
        storage_chunks=len(records) * count,
        rows_crossing_chunks=split_rows,
        whole_bytes_by_rank=whole_bytes,
        zigzag_bytes_by_rank=zigzag_bytes,
    )


class MeasuredPool(Pool):
    """Measure the requests actually handed to Mooncake without tracing the payload."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = Counter()

    def read_into(self, target, sources):
        super().read_into(target, sources)
        with self.lock:
            self.requests["regions"] += len(sources)
            self.requests["batches"] += len({s.session for s in sources})


class WholeChunks(Reader):
    """Control only. Round packed intervals out to whole chunks, then discard excess bytes."""

    def packed(self, lengths, padding, manifests):
        sources, slices = [], []
        cursor = 0
        if self.order == "zigzag":
            ranges = ((doc, lo, hi) for doc, n in enumerate(lengths) for lo, hi in zigzag(n, self.cp, self.rank))
        else:
            ranges = packed_ranges(lengths, padding, self.cp, self.rank)
        for doc, lo, hi in ranges:
            manifest = manifests[doc]
            layout = Layout(**manifest["layout"])
            for _, i, offset, size in layout.spans(0, [(lo, hi)]):
                chunk = Region(**manifest[self.placement][i])
                sources.append(chunk)
                slices.append(slice(cursor + offset, cursor + offset + size))
                cursor += chunk.size
        raw = memoryview(self.pool.read(sources))
        result = b"".join(raw[s] for s in slices)
        return result, [sum(lengths) // self.cp, 40, 8], "uint8"
