"""Synthetic nucleus masks and independent label-row digests for CP32."""

import hashlib

import numpy as np

from prime_rl.transports.batch.types import SamplerSupport


def digest(counts, replayed, ids):
    h = hashlib.sha256(counts)
    h.update(replayed)
    h.update(ids)
    return h.digest()


def intervals(tokens, index, order):
    """Reference using the final four-document group. The writer never sees these cuts."""
    n = tokens[index]
    if order == "zigzag":
        width = n // 64
        for i in range(64):
            yield min(i, 63 - i), i * width + 1, min(n, (i + 1) * width + 1)
    else:
        group = index - index % 4
        width = sum(tokens[group : group + 4]) // 32
        base = sum(tokens[group:index])
        for rank in range(32):
            a = max(0, rank * width + 1 - base)
            b = min(n, (rank + 1) * width + 1 - base)
            if a < b:
                yield rank, a, b


def generate(index, tokens, order):
    n = tokens[index]
    # For geometric probabilities (1-r)*r**k, the first K tokens cover 1-r**K.
    rng = np.random.default_rng(7301 + index)
    decay = rng.uniform(0.1, 0.9, n)
    counts = np.ceil(np.log(0.05) / np.log(decay)).astype(np.int32)
    counts[: n // 4] = 0
    flags = counts > 0
    offsets = np.empty(n + 1, np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    # Distinct IDs within each row (K <= 29), randomized upper bits.
    ids = rng.integers(0, 151936 // 32, offsets[-1], dtype=np.int32)
    ids *= 32
    ids += np.arange(len(ids), dtype=np.int32) % 32
    checks = [[] for _ in range(32)]
    for rank, a, b in intervals(tokens, index, order):
        checks[rank].append((a, b, digest(counts[a:b], flags[a:b], ids[offsets[a] : offsets[b]])))
    return SamplerSupport(ids.tobytes(), counts.tobytes(), flags.tobytes()), checks


def verify(support, rank, lengths, checks):
    counts = np.frombuffer(support.counts, np.int32)
    flags = memoryview(support.replayed)
    ids = memoryview(support.ids)
    base = pos = 0
    for n, expected in zip(lengths, checks, strict=True):
        for a, b, reference in expected[rank]:
            rows = counts[base + a : base + b]
            end = pos + int(rows.sum()) * 4
            assert digest(rows, flags[base + a : base + b], ids[pos:end]) == reference
            pos = end
        base += n
    assert pos == len(ids)
