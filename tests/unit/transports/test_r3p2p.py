"""CPU-only routing and layout checks independent of a running fabric."""

from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import pytest

from prime_rl.transports.r3p2p.layout import Layout, packed_ranges, zigzag
from prime_rl.transports.r3p2p.routing import Link, Router
from prime_rl.transports.r3p2p.transport import Region, blocks, select


def test_shortest_path_matches_exhaustive_simple_paths():
    rng = np.random.default_rng(123)
    sites = "abcd"
    links = [
        Link(a, b, int(rng.integers(1, 12)), int(rng.integers(1, 5000)), i % 3)
        for i, (a, b) in enumerate(permutations(sites, 2))
    ]
    router = Router(links)
    for a, b in permutations(sites, 2):
        via = set(sites) - {a, b}
        for size in [1, 1 << 20, 20 << 20, 160 << 20]:

            def cost(path):
                return sum(router.edges[i][j].finish(0, 0, size)[1] for i, j in zip(path, path[1:]))

            routes = [(a, *p, b) for n in range(3) for p in permutations(via, n)]
            path, eta = router.plan(a, b, size, reserve=False, now=0)
            assert eta == pytest.approx(min(map(cost, routes)))
            assert cost(path) == pytest.approx(eta)


def test_link_reservations_do_not_race():
    router = Router([Link("s", "t", 0, 1), Link("s", "r", 0, 2), Link("r", "t", 0, 2)])
    with ThreadPoolExecutor(8) as workers:
        plans = list(workers.map(lambda _: router.plan("s", "t", 1 << 20, now=0), range(60)))
    assert len({p for p, _ in plans}) == 2
    assert max(eta for _, eta in plans) <= 21
    assert router.plan("t", "t", 4, now=0) == (("t",), 0)
    with pytest.raises(ValueError, match="no route"):
        router.plan("t", "s", 1)
    with pytest.raises(ValueError):
        Link("a", "b", float("nan"), 1)


@pytest.mark.parametrize("n,cp", [(3, 4), (17, 4), (48, 8), (128, 4)])
def test_zigzag_pp_exact_cover(n, cp):
    layout = Layout(n, 5, 2, "int16", cp, ((0, 3), (2, 1, 4)))
    raw = np.arange(n * 5 * 2, dtype=np.int16).reshape(n, 5, 2)
    packed = layout.pack(raw)
    source = Region("producer", "host", 0, packed.nbytes)
    chunks = [source.slice(offset, size) for offset, size, _ in blocks(layout, ["x", "y"])]
    reads = np.zeros(source.size, dtype=np.uint8)
    for pp, ids in enumerate(layout.stages):
        for r in range(cp):
            spans = zigzag(n, cp, r)
            regions = select(layout, chunks, pp, spans)
            pieces = []
            for part in regions:
                idx = slice(part.address, part.address + part.size)
                reads[idx] += 1
                pieces.append(packed[idx].tobytes())
            assert b"".join(pieces) == b"".join(raw[lo:hi, ids, :].tobytes() for lo, hi in spans)
    assert np.all(reads == 1)


@pytest.mark.parametrize("lengths,pad,cp", [([17, 13, 9], 1, 4), ([2, 1], 13, 8), ([5, 1, 10], 0, 2)])
def test_real_packing_layout_with_truncation_and_tiled_padding(lengths, pad, cp):
    docs = [np.arange(n + 3) + i * 100 for i, n in enumerate(lengths)]
    flat = np.concatenate([a[:n] for a, n in zip(docs, lengths)])
    for r, expected in enumerate(np.split(np.resize(flat, len(flat) + pad), cp)):
        parts = [docs[i][lo:hi] for i, lo, hi in packed_ranges(lengths, pad, cp, r)]
        np.testing.assert_array_equal(np.concatenate(parts), expected)


def test_invalid_span_or_layer_mapping():
    with pytest.raises(ValueError):
        Layout(5, 3, 2, "uint8", 4, ((0, 1), (1,)))
    with pytest.raises(ValueError):
        Region("producer", "host", 7, 32).slice(16, 17)


@pytest.mark.parametrize("multiplier", [2, 3, 4, 8, 16])
@pytest.mark.parametrize("cp", [4, 32])
def test_four_document_crossings_and_whole_chunk_overhead(cp, multiplier):
    # The writer receives only individual documents. Shuffling and CP assignment happen later.
    lengths = [1024, 1216, 1984, 1536]
    docs = []
    for n in lengths:
        layout = Layout(n, 1, 1, "uint8", cp, ((0,),), multiplier)
        parts = [Region("a", "s", offset, size) for offset, size, _ in blocks(layout, ["t"])]
        assert len(parts) == multiplier * cp
        assert sum(r.size for r in parts) == n
        docs.append((layout, parts))
    for order in ("packed", "zigzag"):
        hits = [np.zeros(n, dtype=int) for n in lengths]
        whole_bytes = 0
        for rank in range(cp):
            if order == "packed":
                ranges = list(packed_ranges(lengths, 0, cp, rank))
            else:
                ranges = [(i, lo, hi) for i, n in enumerate(lengths) for lo, hi in zigzag(n, cp, rank)]
            actual = 0
            for doc, lo, hi in ranges:
                layout, parts = docs[doc]
                for span in select(layout, parts, 0, [(lo, hi)]):
                    hits[doc][span.address : span.address + span.size] += 1
                    actual += span.size
                whole_bytes += sum(r.size for r in parts if r.address < hi and r.address + r.size > lo)
            assert actual * cp == sum(lengths)
        assert all(np.all(a == 1) for a in hits)
        if order == "zigzag" and multiplier % 2 == 0:
            assert whole_bytes == sum(lengths)
        else:
            assert whole_bytes > sum(lengths)


def test_broadcast_reserves_shared_prefix_once_and_excludes_full_relays():
    size = 1 << 20
    router = Router(
        [
            Link("t", "r", 0, 2),
            Link("r", "a", 0, 4),
            Link("r", "b", 0, 4),
            Link("t", "a", 0, 1),
            Link("t", "b", 0, 1),
        ]
    )
    space = {"r": size, "a": size, "b": size}
    tree = router.broadcast("t", ["a", "b", "r", "a"], size, free_bytes=space, now=0)
    assert tree.paths["a"] == ("t", "r", "a")
    assert tree.paths["b"] == ("t", "r", "b")
    assert tree.completion_s == 0.75
    assert tree.required_bytes == space
    assert router.available["t", "r"] == 0.5
    space["r"] -= 1
    direct = router.broadcast("t", ["a", "b"], size, free_bytes=space, now=1, reserve=False)
    assert direct.completion_s == 1
    assert direct.required_bytes == {"a": size, "b": size}
    with pytest.raises(BufferError):
        router.broadcast("t", ["a", "r"], size, free_bytes=space, now=1)
    with pytest.raises(ValueError, match="no route"):
        router.broadcast("t", ["a", "missing"], size)
    assert ("t", "a") not in router.available


@pytest.mark.parametrize("workers", [1, 4])
def test_shared_zstd_frames_match_one_shot_across_samples(workers):
    import pyzstd

    from prime_rl.transports.r3p2p.runtime import FrameCompressor, decode_frame

    encoder = FrameCompressor(workers)
    options = {pyzstd.CParameter.compressionLevel: 1, pyzstd.CParameter.checksumFlag: 1}

    def check(seed):
        data = np.random.default_rng(seed).integers(256, size=256 * 1024 + seed, dtype=np.uint8)
        cuts = [0, len(data)] if seed == 0 else [0, 3, 257, 8192, 145000, len(data)]
        ranges = [(a, b - a, f"train{i % 2}") for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
        encoded, manifest, cpu = encoder.encode(data, iter(ranges))
        assert cpu >= 0
        cursor = 0
        for (offset, length, target), (a, size, site) in zip(manifest, ranges, strict=True):
            assert offset == cursor and target == site
            raw = data[a : a + size].tobytes()
            frame = encoded[offset : offset + length].tobytes()
            assert frame == pyzstd.compress(raw, options)
            assert decode_frame(frame, size) == raw
            cursor += length
        assert cursor == len(encoded)
        bad = bytearray(frame)
        bad[-1] ^= 1
        with pytest.raises(pyzstd.ZstdError):
            decode_frame(bad, size)

    try:
        with ThreadPoolExecutor(3) as producers:
            list(producers.map(check, range(9)))
    finally:
        if encoder.pool:
            encoder.pool.shutdown()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_zstd_workers(workers):
    from prime_rl.transports.r3p2p.runtime import FrameCompressor

    with pytest.raises(ValueError, match="zstd_workers"):
        FrameCompressor(workers)


@pytest.mark.parametrize("multiplier", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("order", ["packed", "zigzag"])
def test_ragged_support_label_ownership(order, multiplier):
    from prime_rl.transports.batch.types import SamplerSupport
    from prime_rl.transports.r3p2p.support import label_ranges, pack_support, read_support

    # Include non-empty first rows, an absent document and one-token chunks.
    lengths = [16, 8, 24]
    buffers = {}
    manifests = []
    rows = []
    for doc, n in enumerate(lengths):
        if doc == 1:
            manifests.append({})
            rows.extend([[] for _ in range(n)])
            continue
        entries = [[doc * 1000 + 10 * j + k for k in range((j + 2) % 4)] for j in range(n)]
        rows.extend(entries)
        counts = np.array(list(map(len, entries)), np.int32)
        support = SamplerSupport(
            np.array(sum(entries, []), np.int32).tobytes(), counts.tobytes(), (counts > 0).tobytes()
        )
        data, spans, meta = pack_support(support, 3, multiplier, "train")
        parts = []
        for a, size, dst in spans:
            assert dst == "train"
            key = len(buffers) + 1
            buffers[key] = data[a : a + size].tobytes()
            parts.append(dict(site="a", session="s", address=key, size=size))
        manifests.append(dict(support=dict(meta, source=parts, placed=parts, compression="none")))

    def fetch(placed, source):
        assert len(set(placed)) == len(placed)
        return b"".join(buffers[p.address] for p in source)

    for rank in range(4):
        intervals = label_ranges(lengths, 0, 4, rank, order, False)
        actual = read_support(lengths, 0, manifests, intervals, fetch, None)
        if order == "packed":
            owners = np.repeat(np.arange(4), 12)
        else:
            owners = np.concatenate([np.repeat([0, 1, 2, 3, 3, 2, 1, 0], n // 8) for n in lengths])
        expected = [row if i and owners[i - 1] == rank else [] for i, row in enumerate(rows)]
        np.testing.assert_array_equal(np.frombuffer(actual.counts, np.int32), list(map(len, expected)))
        np.testing.assert_array_equal(np.frombuffer(actual.ids, np.int32), sum(expected, []))
        np.testing.assert_array_equal(np.frombuffer(actual.replayed, np.bool_), list(map(bool, expected)))
        assert actual.logprobs is None


def test_invalid_support_frames():
    from prime_rl.transports.batch.types import SamplerSupport
    from prime_rl.transports.r3p2p.support import pack_support, read_support

    counts = np.array([0, 1], np.int32).tobytes()
    for support in [
        SamplerSupport(b"", counts, bytes(2)),
        SamplerSupport(bytes(4), counts, bytes(2), bytes(3)),
        SamplerSupport(bytes(4), counts, b""),
    ]:
        with pytest.raises(ValueError):
            pack_support(support, 1, 1, "train")
    _, _, meta = pack_support(SamplerSupport(bytes(4), counts, bytes(2)), 1, 1, "train")
    meta.update(source=[], placed=[])
    with pytest.raises(ValueError, match="incomplete"):
        read_support([2], 0, [dict(support=meta)], [(0, 2)], None, None)
