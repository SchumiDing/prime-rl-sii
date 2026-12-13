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
                cp=32,
                target="train",
                capacity_mib=28672,
                compression=args.compression,
                zstd_workers=args.zstd_workers,
                chunks_per_cp=args.multiplier,
            )
        )
        for site in ("local", "fast", "slow")
    ]
    staging = new_pool(dict(cfg, site="fast", capacity_mib=args.relay_mib), staging=True)
    server = relay(tuple(cfg["peers"]["fast"]), staging, key)
    pools = [new_pool(dict(cfg, site="train", capacity_mib=512, cache_mib=64)) for _ in range(4)]
    readers = [Reader(pools[i // 8], i, 32, order="zigzag") for i in range(32)]
    stats = dict(
        samples=args.samples,
        cp=32,
        codec=args.compression,
        zstd_workers=args.zstd_workers,
        multiplier=args.multiplier,
        raw_bytes=sum(tokens) * 320,
        relay_limit=staging.capacity,
    )

    def produce(i):
        a = routes(i, tokens[i])
        checks = [hashlib.sha256(chunk).digest() for chunk in a.reshape(64, -1)]
        body = SimpleNamespace(routed_experts=SimpleNamespace(shape=a.shape, dtype="uint8", data=memoryview(a)))
        pins, manifest = writers[i % 3].put(body)
        return i, (pins, manifest, checks)

    def consume(rank):
        batch = [records[i] for i in ids]
        data, _, _ = readers[rank].packed([tokens[i] for i in ids], 0, [m for _, m, _ in batch])
        view = memoryview(data)
        pos = 0
        for i, (_, _, checks) in zip(ids, batch, strict=True):
            size = tokens[i] * 320 // 64
            for index in (rank, 63 - rank):
                assert hashlib.sha256(view[pos : pos + size]).digest() == checks[index]
                pos += size
        assert pos == len(view)

    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(4) as ex:
            records = dict(ex.map(produce, order))
        stats["publish_s"] = time.perf_counter() - start
        stats["compression_cpu_s"] = sum(w.compression_cpu for w in writers)
        stats["encoded_bytes"] = sum(w.publisher.pool.used for w in writers)
        stats["relay_bytes"] = staging.used
        stats["slow_chunks"] = sum(len(r[1]["placed"]) for i, r in records.items() if i % 3 == 2)
        stats["staged_chunks"] = sum(
            p["site"] == "fast" for i, r in records.items() if i % 3 == 2 for p in r[1]["placed"]
        )
        accounting = staging.master.call("stats")
        assert sum(accounting["used"].values()) == staging.used + stats["encoded_bytes"]
        assert 0 < staging.used <= staging.capacity
        assert 0 < stats["staged_chunks"] < stats["slow_chunks"]
        start = time.perf_counter()
        with ThreadPoolExecutor(32) as ex:
            for base in range(0, args.samples, 4):
                ids = range(base, base + 4)
                list(ex.map(consume, range(32)))
                for i in ids:
                    writers[i % 3].release(records.pop(i)[0])
        stats["consume_s"] = time.perf_counter() - start
        for pool in pools:
            pool.drain()
        stats["read_bytes"] = sum(sum(p.bytes.values()) for p in pools)
        stats["verified_slices"] = args.samples * 64
        stats["active_after"] = staging.master.call("stats")["active"]
        stats["registered_after"] = sum(p.used for p in [*pools, staging, *[w.publisher.pool for w in writers]])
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
    parser.add_argument("--multiplier", type=int, default=2)
    parser.add_argument("--zstd-workers", type=int, default=1, help="compression workers shared by one writer")
    args = parser.parse_args()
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
