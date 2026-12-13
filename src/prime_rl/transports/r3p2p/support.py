"""Token-aligned chunks of ragged sampler support for top-p replay."""

from __future__ import annotations

import numpy as np

from prime_rl.transports.batch.types import SamplerSupport

from .layout import cuts, zigzag
from .transport import Region


def pack_support(support, cp, multiplier, destination):
    counts = np.frombuffer(support.counts, np.int32)
    n = len(counts)
    if not n or len(support.replayed) != n or (counts < 0).any():
        raise ValueError("invalid sampler support rows")
    offsets = np.empty(n + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    values = support.logprobs
    if offsets[-1] * 4 != len(support.ids) or (values is not None and len(values) != len(support.ids)):
        raise ValueError("misaligned sampler support entries")
    # Label i uses token row i+1. Offset the interior cuts so a zigzag
    # boundary doesn't require a second large frame for just one row.
    bounds = sorted({0, n, *(min(n, i + 1) for i in cuts(n, cp, multiplier)[1:-1])})
    parts, ranges, frames = [], [], []
    cursor = 0
    for lo, hi in zip(bounds, bounds[1:]):
        a, b = int(offsets[lo]) * 4, int(offsets[hi]) * 4
        size = 5 * (hi - lo) + (b - a) * (2 if values is not None else 1)
        parts.extend(
            (
                memoryview(support.counts)[4 * lo : 4 * hi],
                memoryview(support.replayed)[lo:hi],
                memoryview(support.ids)[a:b],
            )
        )
        if values is not None:
            parts.append(memoryview(values)[a:b])
        frames.append((lo, hi, size))
        ranges.append((cursor, size, destination))
        cursor += size
    meta = dict(
        frames=frames, values=values is not None, tokens=n, empty_first=not counts[0] and not support.replayed[0]
    )
    return np.frombuffer(b"".join(parts), np.uint8), ranges, meta


def inline_support(support):
    data, ranges, meta = pack_support(support, 1, 1, None)
    return dict(**meta, compression="none", inline=[data[o : o + s] for o, s, _ in ranges])


def label_ranges(lengths, padding, cp, rank, order, full):
    total = sum(lengths)
    if not lengths or min(lengths) <= 0 or padding < 0 or (total + padding) % cp:
        raise ValueError("invalid packed sampler layout")
    if full or cp == 1:
        return [(0, total)]
    if order == "packed":
        width = (total + padding) // cp
        return [(rank * width + 1, min(total, (rank + 1) * width + 1))]
    if padding or any(n % (2 * cp) for n in lengths):
        raise ValueError("zigzag requires documents independently aligned to 2*CP")
    ranges = []
    base = 0
    for n in lengths:
        ranges.extend((base + a + 1, min(total, base + b + 1)) for a, b in zigzag(n, cp, rank))
        base += n
    return ranges


def _unpack(frame, n, values, segments):
    counts = np.frombuffer(frame, np.int32, n)
    offsets = np.empty(n + 1, np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    span = int(offsets[-1]) * 4
    if (counts < 0).any() or len(frame) != 5 * n + span * (2 if values else 1):
        raise ValueError("invalid sampler support frame")
    entries = frame[5 * n :]
    for lo, hi in segments:
        a, b = int(offsets[lo]) * 4, int(offsets[hi]) * 4
        yield (
            lo,
            hi,
            frame[4 * lo : 4 * hi],
            frame[4 * n + lo : 4 * n + hi],
            entries[a:b],
            entries[span + a : span + b] if values else None,
        )


def read_support(lengths, padding, manifests, intervals, fetch, decode):
    """Read each intersecting frame once. Leave remote rows empty for the existing label shift."""
    supports = [m.get("support") for m in manifests]
    if not any(supports):
        return None
    values = any(s and s["values"] for s in supports)
    requests = []
    base = 0
    for doc, (length, support) in enumerate(zip(lengths, supports, strict=True)):
        if support:
            if length > support["tokens"]:
                raise ValueError("truncated sampler descriptor")
            end = 0
            for i, (a, b, raw_size) in enumerate(support["frames"]):
                if a != end or b <= a or raw_size < 5 * (b - a):
                    raise ValueError("invalid sampler frame boundaries")
                end = b
                row = base + a
                segments = []
                for lo, hi in intervals:
                    left, right = max(row, lo), min(base + min(b, length), hi)
                    if left < right and not (left == base and right == base + 1 and support["empty_first"]):
                        segments.append((left - row, right - row))
                if segments:
                    requests.append((doc, i, row, b - a, raw_size, segments))
            if end != support["tokens"] or not (
                "inline" in support or len(support["frames"]) == len(support["source"]) == len(support["placed"])
            ):
                raise ValueError("incomplete sampler descriptor")
        base += length
    rows = sum(lengths) + padding
    counts, flags = bytearray(4 * rows), bytearray(rows)
    ids, probs = [], []
    if requests:
        remote = [(d, i) for d, i, *_ in requests if "inline" not in supports[d]]
        sources = [Region(**supports[d]["source"][i]) for d, i in remote]
        placed = [Region(**supports[d]["placed"][i]) for d, i in remote]
        buf = memoryview(fetch(placed, sources)) if remote else memoryview(b"")
        regions = iter(sources)
        cursor = 0
        for doc, i, row, n, raw_size, segments in requests:
            if "inline" in supports[doc]:
                frame = memoryview(supports[doc]["inline"][i])
            else:
                region = next(regions)
                frame = buf[cursor : cursor + region.size]
                cursor += region.size
            if supports[doc]["compression"] == "zstd":
                frame = memoryview(decode(frame, raw_size))
            elif supports[doc]["compression"] != "none" or len(frame) != raw_size:
                raise ValueError("invalid sampler frame codec or size")
            for a, b, c, f, entries, p in _unpack(frame, n, supports[doc]["values"], segments):
                counts[4 * (row + a) : 4 * (row + b)] = c
                flags[row + a : row + b] = f
                ids.append(entries)
                if values:
                    probs.append(p if p is not None else np.full(len(entries) // 4, np.nan, np.float32).tobytes())
        if cursor != len(buf):
            raise ValueError("inconsistent sampler transfer size")
    return SamplerSupport(b"".join(ids), bytes(counts), bytes(flags), b"".join(probs) if values else None)
