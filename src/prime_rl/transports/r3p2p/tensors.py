"""Token-major rollout tensors. The leading axis indexes tokens or ragged entries."""

from __future__ import annotations

import inspect
import math

import numpy as np

from prime_rl.transports.batch.types import TraceTensor

from .layout import cuts, zigzag
from .transport import Region

TRACE_TENSORS_KEY = "prime_rl_trace_tensors"
# Bytes per token in the built-in globally consumed trainer streams.
COLUMNS = dict(
    token_ids=4,
    mask=1,
    sampled=1,
    logprobs=4,
    versions=4,
    rl_weights=4,
    ce_weights=4,
    ref_kl_weights=4,
    ref_logprobs=4,
    mm_token_type_ids=4,
    advantages=4,
)
REQUIRED = ("token_ids", "mask", "sampled", "logprobs", "versions")
DTYPES = {
    name: np.dtype(name).itemsize
    for name in ("float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "bool")
}
DTYPES["bfloat16"] = 2


def as_tensor(value, *, alignment="token", counts=None):
    """Freeze a NumPy array or a PyTorch tensor, including BF16, without dtype conversion."""
    if isinstance(value, TraceTensor):
        if counts is not None or alignment != "token":
            raise ValueError("already encoded trace tensor")
        return value
    if hasattr(value, "detach"):
        import torch

        value = value.detach().cpu().contiguous()
        dtype = str(value.dtype).removeprefix("torch.")
        data = value.view(torch.uint8).numpy().tobytes()
    else:
        value = np.asarray(value)
        if not value.dtype.isnative:
            raise ValueError("trace tensor needs native byte order")
        dtype = value.dtype.name
        data = value.tobytes()
    if counts is not None:
        if hasattr(counts, "detach"):
            counts = counts.detach().cpu().numpy()
        counts = np.asarray(counts)
        if (
            counts.ndim != 1
            or counts.dtype.kind not in "iu"
            or (counts < 0).any()
            or (counts > np.iinfo(np.int32).max).any()
        ):
            raise ValueError("invalid trace tensor counts")
        counts = counts.astype(np.int32, copy=False).tobytes()
    tensor = TraceTensor(data, list(value.shape), dtype, alignment, counts)
    validate(tensor)
    return tensor


def attach_trace_tensor(trace, branch_index, name, value, *, alignment="token", counts=None):
    """Call on a completed branch before PayloadHook.keep. Trace info is drained on publication."""
    if not name.isidentifier() or name in (*COLUMNS, "mm_refs", "routed_experts", "sampler_support"):
        raise ValueError(f"reserved or invalid trace tensor name {name!r}")
    tensors = trace.info.setdefault(TRACE_TENSORS_KEY, {}).setdefault(str(branch_index), {})
    if name in tensors:
        raise ValueError(f"duplicate trace tensor {name}")
    tensors[name] = as_tensor(value, alignment=alignment, counts=counts)


def validate(tensor, tokens=None):
    shape = tensor.shape
    if (
        not shape
        or any(type(i) is not int or i < 0 for i in shape)
        or not all(shape[1:])
        or tensor.alignment not in ("token", "label")
        or tensor.dtype not in DTYPES
    ):
        raise ValueError("invalid trace tensor shape, dtype or alignment")
    stride = math.prod(shape[1:]) * DTYPES[tensor.dtype]
    if tensor.nbytes != shape[0] * stride:
        raise ValueError("trace tensor byte count does not match shape")
    n = shape[0]
    if tensor.counts is not None:
        counts = np.frombuffer(tensor.counts, np.int32)
        if (counts < 0).any() or counts.sum() != n:
            raise ValueError("trace tensor counts do not match entries")
        n = len(counts)
    if not n or (tokens is not None and tokens != n):
        raise ValueError("trace tensor rows do not match sample")
    return n, stride


def pack_tensor(tensor, cp, multiplier, destination, tokens=None):
    n, stride = validate(tensor, tokens)
    shift = int(tensor.alignment == "label")
    bounds = sorted({0, n, *(min(n, i + shift) for i in cuts(n, cp, multiplier)[1:-1])})
    ragged = tensor.counts is not None
    if ragged:
        offsets = np.empty(n + 1, np.int64)
        offsets[0] = 0
        np.cumsum(np.frombuffer(tensor.counts, np.int32), out=offsets[1:])
    parts, frames, ranges = [], [], []
    pos = 0
    data = memoryview(tensor.raw)
    for a, b in zip(bounds, bounds[1:]):
        if ragged:
            lo, hi = int(offsets[a]) * stride, int(offsets[b]) * stride
            parts.extend((memoryview(tensor.counts)[4 * a : 4 * b], data[lo:hi]))
            size = 4 * (b - a) + hi - lo
        else:
            size = (b - a) * stride
        frames.append((a, b, size))
        ranges.append((pos, size, destination))
        pos += size
    meta = dict(
        tokens=n, tail=tensor.shape[1:], dtype=tensor.dtype, alignment=tensor.alignment, ragged=ragged, frames=frames
    )
    return np.frombuffer(b"".join(parts) if ragged else data, np.uint8), ranges, meta


def _slice(data, counts, stride, a, b):
    if counts is None:
        return data[a * stride : b * stride], None
    sizes = np.frombuffer(counts, np.int32)
    if (sizes < 0).any() or int(sizes.sum()) * stride != len(data):
        raise ValueError("invalid ragged frame")
    start = int(sizes[:a].sum()) * stride
    return data[start : start + int(sizes[a:b].sum()) * stride], counts[4 * a : 4 * b]


def read_tensor(meta, intervals, fetch, decode):
    """Read only overlapping frames and reuse each frame for multiple intersections."""
    stride = DTYPES[meta["dtype"]] * math.prod(meta["tail"])
    if stride <= 0 or any(a < 0 or a >= b or b > meta["tokens"] for a, b in intervals):
        raise ValueError("invalid trace tensor range")
    if "inline" in meta:
        t = meta["inline"]
        view = memoryview(t.raw)
        slices = [_slice(view, t.counts, stride, a, b) for a, b in intervals]
        data = b"".join(piece for piece, _ in slices)
        return TraceTensor(
            data,
            [len(data) // stride, *t.shape[1:]],
            t.dtype,
            t.alignment,
            b"".join(counts for _, counts in slices) if t.counts is not None else None,
        )
    requests = []
    end = 0
    for i, (a, b, size) in enumerate(meta["frames"]):
        if a != end or b <= a or size <= 0:
            raise ValueError("invalid trace tensor frames")
        end = b
        spans = [(max(a, lo) - a, min(b, hi) - a) for lo, hi in intervals if max(a, lo) < min(b, hi)]
        if spans:
            requests.append((i, b - a, size, spans))
    if end != meta["tokens"] or not (len(meta["frames"]) == len(meta["source"]) == len(meta["placed"])):
        raise ValueError("incomplete trace tensor frames")
    sources = [Region(**meta["source"][i]) for i, *_ in requests]
    placed = [Region(**meta["placed"][i]) for i, *_ in requests]
    buf = memoryview(fetch(placed, sources))
    pos = 0
    parts, counts = [], []
    for (_, n, size, spans), src in zip(requests, sources, strict=True):
        raw = buf[pos : pos + src.size]
        pos += src.size
        if meta["compression"] == "zstd":
            raw = memoryview(decode(raw, size))
        elif meta["compression"] != "none" or len(raw) != size:
            raise ValueError("invalid trace tensor codec or size")
        if meta["ragged"]:
            rows, raw = raw[: 4 * n], raw[4 * n :]
            if len(rows) != 4 * n:
                raise ValueError("truncated counts")
        else:
            rows = None
            if len(raw) != n * stride:
                raise ValueError("invalid dense frame")
        for lo, hi in spans:
            data, c = _slice(raw, rows, stride, lo, hi)
            parts.append(data)
            if c is not None:
                counts.append(c)
    if pos != len(buf):
        raise ValueError("inconsistent tensor transfer size")
    data = b"".join(parts)
    return TraceTensor(
        data,
        [len(data) // stride, *meta["tail"]],
        meta["dtype"],
        meta["alignment"],
        b"".join(counts) if meta["ragged"] else None,
    )


def packed_tensors(lengths, padding, manifests, cp, rank, order, fetch, decode):
    """Return compact rank-local tensors in CP order. Missing rows and padding are empty."""
    docs = [m.get("tensors", {}) for m in manifests]
    names = sorted({name for doc in docs for name in doc})
    if not names:
        return None
    total = sum(lengths) + padding
    if total % cp or padding < 0 or len(lengths) != len(docs):
        raise ValueError("invalid packed tensor length")
    width = total // cp
    spans = [(rank * width, (rank + 1) * width)]
    if order == "zigzag":
        if padding or any(n % (2 * cp) for n in lengths):
            raise ValueError("zigzag needs aligned docs")
        spans = []
        base = 0
        for n in lengths:
            spans.extend((base + a, base + b) for a, b in zigzag(n, cp, rank))
            base += n
    result = {}
    for name in names:
        first = next(doc[name] for doc in docs if name in doc)
        tail, dtype, alignment, ragged = (first[k] for k in ("tail", "dtype", "alignment", "ragged"))
        stride = DTYPES[dtype] * math.prod(tail)
        shift = int(alignment == "label")
        pieces, counts = [], []
        base = used = 0

        def empty(n):
            if ragged:
                counts.append(bytes(n * 4))
            else:
                pieces.append(bytes(n * stride))

        for n, doc in zip(lengths, docs, strict=True):
            ranges = [
                (max(0, a + shift - base), min(n, b + shift - base))
                for a, b in spans
                if a + shift < base + n and b + shift > base
            ]
            base += n
            length = sum(b - a for a, b in ranges)
            used += length
            if name not in doc:
                empty(length)
                continue
            meta = doc[name]
            if (tail, dtype, alignment, ragged) != (
                meta["tail"],
                meta["dtype"],
                meta["alignment"],
                meta["ragged"],
            ) or meta["tokens"] < n:
                raise ValueError(f"incompatible trace tensor {name}")
            if length:
                part = read_tensor(meta, ranges, fetch, decode)
                pieces.append(part.raw)
                if ragged:
                    counts.append(part.counts)
        empty(width - used)
        data = b"".join(pieces)
        result[name] = TraceTensor(
            data, [len(data) // stride, *tail], dtype, alignment, b"".join(counts) if ragged else None
        )
    return result


def inline(tensor):
    n, _ = validate(tensor)
    return dict(
        tokens=n,
        tail=tensor.shape[1:],
        dtype=tensor.dtype,
        alignment=tensor.alignment,
        ragged=tensor.counts is not None,
        inline=tensor,
    )


def columns(body, targets, default):
    """Coalesce small, globally consumed token streams with the same destination."""
    groups = {}
    n = len(body.token_ids) // 4
    for name, size in COLUMNS.items():
        data = getattr(body, name)
        if data is None:
            continue
        if len(data) != n * size:
            raise ValueError(f"misaligned {name}")
        dst = targets.get(name, default)
        # Credit and reference scoring can arrive separately after publication.
        key = name if name in ("advantages", "ref_logprobs") else "tokens:" + dst
        groups.setdefault((key, dst), []).append(name)
    for (key, dst), names in groups.items():
        width = sum(COLUMNS[name] for name in names)
        data = np.empty((n, width), np.uint8)
        offset = 0
        for name in names:
            size = COLUMNS[name]
            data[:, offset : offset + size] = np.frombuffer(getattr(body, name), np.uint8).reshape(n, size)
            offset += size
        yield key, dst, names, TraceTensor(data.tobytes(), [n, width], "uint8")


def unpack_columns(tensor, names):
    data = np.frombuffer(tensor.raw, np.uint8).reshape(tensor.shape)
    offset = 0
    for name in names:
        size = COLUMNS[name]
        yield name, data[:, offset : offset + size].tobytes()
        offset += size
    if offset != tensor.shape[1]:
        raise ValueError("invalid column group width")


def model_inputs(model, values, counts, device):
    """Resolve only explicitly supported arguments. Never pass arbitrary names to **kwargs."""
    adapter = getattr(model, "prepare_trace_inputs", None)
    if adapter is not None:
        return adapter(values, counts, device=device)
    params = inspect.signature(model.forward).parameters
    inputs = {}
    for name, tensor in values.items():
        if (
            name not in params
            or params[name].kind not in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            or name in counts
        ):
            raise ValueError(f"model needs prepare_trace_inputs for trace tensor {name!r}")
        inputs[name] = tensor.to(device)
    return inputs
