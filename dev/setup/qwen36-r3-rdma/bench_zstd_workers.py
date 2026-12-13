"""Isolate ordered frame encoding from generation, transport and SHA-256 checks."""

import argparse
import hashlib
import json
import random
import statistics
import time

import pyzstd
from variable_r3 import routes

from prime_rl.transports.r3p2p.layout import Layout
from prime_rl.transports.r3p2p.runtime import FrameCompressor
from prime_rl.transports.r3p2p.transport import blocks


def one_shot(data, ranges):
    options = {pyzstd.CParameter.compressionLevel: 1, pyzstd.CParameter.checksumFlag: 1}
    raw = memoryview(data).cast("B")
    frames, encoded = [], []
    cursor = 0
    for offset, size, target in ranges:
        frame = pyzstd.compress(raw[offset : offset + size], options)
        frames.append(frame)
        encoded.append((cursor, len(frame), target))
        cursor += len(frame)
    return b"".join(frames), encoded


def native_batch(data, ranges, compressor, workers):
    raw = memoryview(data).cast("B")
    frames = compressor.multi_compress_to_buffer(
        [raw[offset : offset + size] for offset, size, _ in ranges], threads=workers
    )
    encoded = []
    cursor = 0
    for frame, (_, _, target) in zip(frames, ranges, strict=True):
        encoded.append((cursor, len(frame), target))
        cursor += len(frame)
    return b"".join(frames), encoded


def measure(data, multiplier, repeats, native):
    layout = Layout(len(data), 40, 8, "uint8", 32, [list(range(40))], multiplier)
    ranges = list(blocks(layout, ["train"]))
    encoders = {str(n): FrameCompressor(n) for n in (1, 2, 4, 8, 16)}
    order = ["one_shot", *encoders]
    if native:
        order += ["native4", "native8", "native16"]
    rng = random.Random(4085)
    elapsed = {k: [] for k in order}
    cpu = {k: [] for k in order}
    try:
        for trial in range(repeats + 1):
            if trial:
                rng.shuffle(order)
            for name in order:
                start = time.perf_counter()
                cpu_start = time.process_time()
                if name == "one_shot":
                    output, manifest = one_shot(data, ranges)
                elif name.startswith("native"):
                    output, manifest = native_batch(data, ranges, native, int(name[6:]))
                else:
                    output, manifest, _ = encoders[name].encode(data, ranges)
                cpu_sec = time.process_time() - cpu_start
                wall_sec = time.perf_counter() - start
                digest = hashlib.sha256(output).digest()
                if not trial and name == "one_shot":
                    reference = digest, manifest
                if name.startswith("native"):
                    if not trial and name == "native4":
                        native_reference = digest, manifest
                        raw = memoryview(data).cast("B")
                        for (a, n, site), (b, size, target) in zip(ranges, manifest, strict=True):
                            assert site == target and pyzstd.decompress(output[b : b + size]) == raw[a : a + n]
                    assert (digest, manifest) == native_reference
                else:
                    assert (digest, manifest) == reference
                if trial:
                    elapsed[name].append(wall_sec * 1000)
                    cpu[name].append(cpu_sec * 1000)
                del output
    finally:
        for enc in encoders.values():
            if enc.pool:
                enc.pool.shutdown()
    return dict(
        frames=len(ranges),
        encoded_bytes=sum(n for _, n, _ in reference[1]),
        native_bytes=sum(n for _, n, _ in native_reference[1]) if native else None,
        median_ms={k: round(statistics.median(v), 2) for k, v in elapsed.items()},
        median_cpu_ms={k: round(statistics.median(v), 2) for k, v in cpu.items()},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--native", action="store_true", help="also time zstandard's native batch API")
    args = parser.parse_args()
    native, version = None, None
    if args.native:
        import zstandard

        native = zstandard.ZstdCompressor(level=1, write_checksum=True, write_content_size=True)
        version = [zstandard.__version__, zstandard.ZSTD_VERSION]
    data = routes(0, 384 * 1024)
    print(
        json.dumps(
            dict(
                tokens=len(data),
                raw_bytes=data.nbytes,
                pyzstd=pyzstd.__version__,
                libzstd=pyzstd.zstd_version,
                repeats=args.repeats,
                native=version,
                runs=[measure(data, m, args.repeats, native) for m in (2, 4, 16)],
            )
        )
    )


if __name__ == "__main__":
    main()
