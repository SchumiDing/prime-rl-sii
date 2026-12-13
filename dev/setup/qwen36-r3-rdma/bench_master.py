"""Single CPU host, real Mooncake TCP, CP32, bounded relay, independent slice checks."""

import argparse
import hashlib
import json
import os
import random
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import topp_fixture
from variable_r3 import lengths, routes

from prime_rl.transports.r3p2p.placement import Client
from prime_rl.transports.r3p2p.runtime import Reader, Writer, new_pool
from prime_rl.transports.r3p2p.transport import relay

IP = "127.0.0.1"
LINKS = [
    dict(src="slow", dst="train", latency_ms=12, mib_s=128),
    dict(src="slow", dst="fast", latency_ms=2, mib_s=1550),
    dict(src="fast", dst="train", latency_ms=2, mib_s=1024),
    dict(src="local", dst="train", latency_ms=0.15, mib_s=3900),
]


def free_port():
    with socket.socket() as sock:
        sock.bind((IP, 0))
        return sock.getsockname()[1]


def replay(cfg, key, args):
    tokens = lengths(args.samples, 512 * 1024)
    order = list(range(args.samples))
    random.Random(4085).shuffle(order)
    writers = [
        Writer(
            dict(
                cfg,
                site=site,
                cp=1 if args.uncut else 32,
                target="train",
                capacity_mib=28672,
                compression=args.compression,
                support_compression=args.support_compression or args.compression,
                zstd_workers=args.zstd_workers,
                chunks_per_cp=1 if args.uncut else args.multiplier,
            )
        )
        for site in ("local", "fast", "slow")
    ]
    staging = new_pool(dict(cfg, site="fast", capacity_mib=args.relay_mib), staging=True)
    server = relay(tuple(cfg["peers"]["fast"]), staging, key)
    pools = [new_pool(dict(cfg, site="train", capacity_mib=512, cache_mib=64)) for _ in range(4)]
    readers = [Reader(pools[i // 8], i, 32, order=args.order) for i in range(32)]
    stats = dict(
        samples=args.samples,
        cp=32,
        codec=args.compression,
        support_codec=args.support_compression or args.compression,
        zstd_workers=args.zstd_workers,
        chunks_per_sample=1 if args.uncut else 32 * args.multiplier,
        multiplier=None if args.uncut else args.multiplier,
        payload=args.payload,
        order=args.order,
        window_s=args.window,
        tokens=sum(tokens),
        raw_bytes=sum(tokens) * 320 if args.payload != "topp" else 0,
        relay_limit=staging.capacity,
    )

    rng = random.Random(2026)
    times = sorted(rng.uniform(0, args.window) for _ in order)

    def produce(item):
        delay, i = item
        if (wait := start + delay - time.perf_counter()) > 0:
            time.sleep(wait)
        checks = []
        masks = None
        support_checks = []
        routes_body = None
        if args.payload != "topp":
            a = routes(i, tokens[i])
            checks = [hashlib.sha256(chunk).digest() for chunk in a.reshape(64, -1)]
            routes_body = SimpleNamespace(shape=a.shape, dtype="uint8", data=memoryview(a))
        if args.payload != "r3":
            masks, support_checks = topp_fixture.generate(i, tokens, args.order)
        body = SimpleNamespace(routed_experts=routes_body, sampler_support=masks)
        before = time.perf_counter()
        pins, manifest = writers[i % 3].put(body)
        return i, (pins, manifest, checks, support_checks, time.perf_counter() - before)

    def consume(rank):
        batch = [records[i] for i in ids]
        lengths = [tokens[i] for i in ids]
        manifests = [r[1] for r in batch]
        if args.payload != "r3":
            support = readers[rank].packed_support(lengths, 0, manifests)
            topp_fixture.verify(support, rank, lengths, [r[3] for r in batch])
        if args.payload == "topp":
            return
        data, _, _ = readers[rank].packed(lengths, 0, manifests)
        view = memoryview(data)
        pos = 0
        for i, (_, _, checks, _, _) in zip(ids, batch, strict=True):
            size = tokens[i] * 320 // 64
            for index in (rank, 63 - rank):
                assert hashlib.sha256(view[pos : pos + size]).digest() == checks[index]
                pos += size
        assert pos == len(view)

    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(4) as ex:
            records = dict(ex.map(produce, zip(times, order, strict=True)))
        stats["publish_s"] = time.perf_counter() - start
        stats["compression_cpu_s"] = sum(w.compression_cpu for w in writers)
        stats["encoded_bytes"] = sum(w.publisher.pool.used for w in writers)
        stats["relay_bytes"] = staging.used
        stats["verified_slices"] = (
            sum(len(group) for r in records.values() for group in r[3]) if args.payload != "r3" else args.samples * 64
        )
        stats["put_worker_s"] = sum(r[4] for r in records.values())
        stats["support_raw_bytes"] = sum(
            size for r in records.values() for _, _, size in r[1].get("support", {}).get("frames", [])
        )
        stats["raw_bytes"] += stats["support_raw_bytes"]
        stats["support_encoded_bytes"] = sum(
            p["size"] for r in records.values() for p in r[1].get("support", {}).get("source", [])
        )
        slow = [
            p
            for i, r in records.items()
            if i % 3 == 2
            for field in (r[1], r[1].get("support", {}))
            for p in field.get("placed", [])
        ]
        stats["slow_chunks"] = len(slow)
        stats["staged_chunks"] = sum(p["site"] == "fast" for p in slow)
        accounting = staging.master.call("stats")
        assert sum(accounting["used"].values()) == staging.used + stats["encoded_bytes"]
        assert 0 < staging.used <= staging.capacity
        assert 0 < stats["staged_chunks"] <= stats["slow_chunks"]
        if args.payload == "r3":
            assert stats["staged_chunks"] < stats["slow_chunks"]
        read_start = time.perf_counter()
        stats["read_verify_s"] = 0.0
        with ThreadPoolExecutor(32) as ex:
            for base in range(0, args.samples, 4):
                ids = range(base, base + 4)
                before = time.perf_counter()
                list(ex.map(consume, range(32)))
                stats["read_verify_s"] += time.perf_counter() - before
                for i in ids:
                    writers[i % 3].release(records.pop(i)[0])
        finish = time.perf_counter()
        stats["e2e_s"] = finish - start
        stats["e2e_basis"] = "wall"
        stats["consume_s"] = finish - read_start
        for pool in pools:
            pool.drain()
        stats["read_bytes"] = sum(sum(p.bytes.values()) for p in pools)
        stats["active_after"] = staging.master.call("stats")["active"]
        stats["registered_after"] = sum(p.used for p in [*pools, staging, *[w.publisher.pool for w in writers]])
        if args.order == "zigzag" and (args.uncut or args.multiplier in (2, 4, 8, 16)):
            # Aligned labels and empty document starts. A single frame is shared within a rank.
            assert stats["read_bytes"] == stats["encoded_bytes"] * (32 if args.uncut else 1)
        assert stats["active_after"] == stats["registered_after"] == 0
        assert not any(staging.master.call("stats")["used"].values())
        print(json.dumps(stats), flush=True)
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--relay-mib", type=int, default=1024)
    parser.add_argument("--compression", choices=["none", "zstd"], default="none")
    parser.add_argument("--support-compression", choices=["none", "zstd"])
    parser.add_argument("--multiplier", type=int, default=2)
    parser.add_argument("--uncut", action="store_true", help="single-frame support read in full by every CP rank")
    parser.add_argument("--zstd-workers", type=int, default=1, help="compression workers shared by one writer")
    parser.add_argument("--order", choices=["packed", "zigzag"], default="zigzag")
    parser.add_argument("--payload", choices=["r3", "topp", "both"], default="r3")
    parser.add_argument("--window", type=float, default=0, help="uniform arrival window in seconds before queuing")
    args = parser.parse_args()
    if args.order == "packed" and args.payload != "topp":
        parser.error("packed reference hashes require --payload topp")
    if args.uncut and args.payload != "topp":
        parser.error("--uncut requires --payload topp")
    os.environ["PRL_NODE_IP"] = IP
    with tempfile.TemporaryDirectory() as folder:
        secret = Path(folder) / "secret"
        key = os.urandom(32)
        secret.write_bytes(key)
        cfg = dict(master=[IP, free_port()], secret_file=str(secret), peers={"fast": [IP, free_port()]})
        path = Path(folder) / "config.json"
        path.write_text(json.dumps(dict(**cfg, links=LINKS)))
        cmd = [
            args.binary,
            "--rpc_address=127.0.0.1",
            f"--port={free_port()}",
            f"--metrics_port={free_port()}",
            "--rpc_thread_num=2",
        ]
        proc = subprocess.Popen(cmd, env=dict(os.environ, MC_R3_CONFIG=str(path)))
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError("master exited")
                try:
                    Client(cfg["master"], key, "ready", 1)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("master startup")
            replay(cfg, key, args)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(10)


if __name__ == "__main__":
    main()
