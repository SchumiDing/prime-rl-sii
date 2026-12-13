"""Three rollout hosts and one or four CPU trainer hosts. Shared directory holds metadata only."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import random
import socket
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import msgspec
import numpy as np
import variable_r3 as variable

from prime_rl.orchestrator.trajectories import BranchSample
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.rl.planner import prepare_batch
from prime_rl.transports.batch.types import SampleRef, StepBatch
from prime_rl.transports.payload import PayloadServer, encode_sample, materialize_micro_batches
from prime_rl.transports.r3p2p.routing import Link, Router
from prime_rl.transports.r3p2p.runtime import Reader
from prime_rl.transports.r3p2p.transport import relay
from prime_rl.utils.cp import shard_for_cp

SITES = ("local", "fast", "slow", "train", "train1", "train2", "train3")
LOCAL_RANKS = 8
# One-way propagation delay in ms, aggregate payload rate in MiB/s.
LINKS = [
    Link("local", "train", 0.15, 3900),
    Link("fast", "train", 2, 1024),
    Link("slow", "train", 12, 128),
    Link("slow", "local", 4, 1100),
    Link("slow", "fast", 2, 1550),
]


class Shaper:
    """One aggregate serialization queue per directed link, shared across reader threads."""

    def __init__(self, shared=None, trainers=1):
        self.router = Router(LINKS)
        self.shared = shared
        self.trainers = trainers

    def __call__(self, src, dst, size):
        edge = self.router.edges[src][dst]
        if self.shared is not None:
            # One aggregate budget across all rank processes, never a budget per rank.
            index = LINKS.index(edge)
            with self.shared.get_lock():
                # Equal bandwidth shares on the four hosts in the same trainer site.
                free, eta = edge.finish(time.monotonic(), self.shared[index], size * self.trainers)
                self.shared[index] = free
            time.sleep(max(0, eta - time.monotonic()))
            return
        with self.router.lock:
            now = time.monotonic()
            free, eta = edge.finish(now, self.router.available.get((src, dst), now), size)
            self.router.available[src, dst] = free
        time.sleep(max(0, eta - time.monotonic()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def wait(path):
    deadline = time.monotonic() + 7200
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        if list(path.parent.glob("*.failed")):
            raise RuntimeError("peer failed")
        time.sleep(0.05)
    return json.loads(path.read_text())


def sample(i, n, cp):
    # Synthetic routes with eight distinct expert IDs per token and layer.
    routes = variable.routes(i, n)
    flags = np.ones(n, dtype=np.bool_)
    branch = SimpleNamespace(routed_experts=routes, sampler_support=None)
    record = BranchSample(
        branch,
        np.arange(n, dtype=np.int32),
        flags,
        flags,
        np.zeros(n, np.float32),
        np.zeros(n, np.int32),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    return encode_sample(record), [digest(x) for x in np.split(routes, 2 * cp)]


def produce(args, server, start):
    folder, site = args.folder, args.site
    jobs = [(t, i) for i, t in enumerate(args.schedule) if i % 3 == SITES.index(site)]

    def put(t, i):
        begin = time.time()
        n = args.lengths[i]
        (body, summary), checks = sample(i, n, args.cp)
        key = f"sample-{i}"
        ready = time.time()
        server.put(key, msgspec.msgpack.encode(body))
        end = time.time()
        manifest = server.registrations[key][1]
        metadata_bytes = len(msgspec.msgpack.encode(manifest))
        ref = SampleRef(
            server.url,
            key,
            n,
            "math",
            key,
            0,
            1.0,
            advantage=1.0,
            policy_start=0,
            fields=summary["fields"],
            routed_shape=summary["routed_shape"],
            routed_dtype=summary["routed_dtype"],
        )
        write(
            folder / f"s{i}.json",
            dict(
                ref=msgspec.to_builtins(ref),
                checks=checks,
                metadata_bytes=metadata_bytes,
                frame_bytes=[r["size"] for r in manifest["source"]] if args.zstd else None,
                scheduled=t,
                begin=begin,
                ready=ready,
                end=end,
            ),
        )
        return key

    cpu_start = time.process_time()
    with cf.ThreadPoolExecutor(4) as executor:
        futures = []
        for t, i in sorted(jobs):
            time.sleep(max(0, start + t - time.time()))
            futures.append(executor.submit(put, t, i))
        keys = [f.result() for f in futures]
    write(
        folder / f"{site}.writer",
        dict(cpu_seconds=time.process_time() - cpu_start, compression_cpu=server.r3.compression_cpu),
    )
    write(folder / f"{site}.ready", len(keys))
    for peer in SITES[:3]:
        wait(folder / f"{peer}.ready")
    pool = server.r3.publisher.pool
    write(folder / f"{site}.pool", dict(registrations=len(pool.live), registered_bytes=pool.used))
    wait(folder / "done")
    for key in keys:
        server.delete(key)
    server.http.shutdown()


def run_rank(args, pool, records, mode, dp, rank, lane, items):
    folder = args.folder
    full = mode in ("full", "placed-full", "root")
    whole = mode in ("whole", "whole-zigzag")
    zigzag = mode in ("zigzag", "whole-zigzag")
    reader_cls = variable.WholeChunks if whole else Reader
    reader = reader_cls(
        pool,
        0 if full else rank,
        1 if full else args.cp,
        order="zigzag" if zigzag else "packed",
        placement="source" if mode in ("direct", "root", "full") else "placed",
    )
    elapsed = []
    with cf.ThreadPoolExecutor(1) as fetcher:
        for item in items:
            ts = time.monotonic()
            result = materialize_micro_batches([item], fetcher, reader)
            assert not result.failed and not result.unbuildable
            tensor = DataLoader._micro_batch_to_tensor(None, result.micro_batches[0])["routed_experts"]
            width = sum(ref.num_tokens for ref in item.samples) // args.cp
            for r in range(args.cp) if mode == "root" else [rank]:
                local = shard_for_cp(tensor, r, args.cp) if full else tensor
                assert tuple(local.shape) == (1, width, 40, 8)
                if args.four_docs and not zigzag:
                    expected = records[item.samples[0].id]["packed_sha"][r]
                    if digest(local.numpy()) != expected:
                        raise ValueError(f"bad packed output on dp={dp} cp={r}")
                else:
                    offset = 0
                    pair = (r, 2 * args.cp - 1 - r) if zigzag else (2 * r, 2 * r + 1)
                    for ref in item.samples:
                        size = ref.num_tokens // (2 * args.cp)
                        for j in pair:
                            if digest(local[0, offset : offset + size].numpy()) != records[ref.id]["checks"][j]:
                                raise ValueError(f"bad data on dp={dp} cp={r} {ref.id} chunk={j}")
                            offset += size
                    assert offset == width
                elapsed.append(time.monotonic() - ts)
            del result, tensor, local
            if not args.overlap and (len(elapsed) % 16 == 0 or len(elapsed) == len(items)):
                write(folder / f"{mode}-{dp}-{rank}-{lane}.progress", len(elapsed))
    with pool.lock:
        pool.requests["decode_cpu"] += reader.decode_cpu
        pool.requests["field_bytes"] += reader.field_bytes
    return elapsed


def init_rank(args, shared, ready):
    global rank_pool, rank_barrier
    rank_barrier = ready
    ip = socket.gethostbyname(socket.gethostname())
    rank_pool = variable.MeasuredPool(
        "train",
        ip,
        4 << 30,
        args.protocol,
        Shaper(shared, args.trainers),
        engines=max(1, args.engines // LOCAL_RANKS),
        cache_bytes=768 << 20,
    )


def warm_rank(_):
    rank_barrier.wait(timeout=180)
    return os.getpid()


def read_process(args, records, mode, dp, rank, items):
    before = Counter(rank_pool.bytes)
    rank_pool.requests.clear()
    cpu_start = time.process_time()
    with cf.ThreadPoolExecutor(args.inflight) as executor:
        jobs = [
            executor.submit(run_rank, args, rank_pool, records, mode, dp, rank, lane, items[lane :: args.inflight])
            for lane in range(min(args.inflight, len(items)))
        ]
        times = [t for job in jobs for t in job.result()]
    counts = Counter(rank_pool.bytes) - before
    rank_pool.drain()
    assert not rank_pool.used
    rank_pool.requests["cpu_seconds"] = time.process_time() - cpu_start
    return times, counts, os.getpid(), rank_pool.requests.copy()


def consume(args, pool, start):
    folder = args.folder
    if not args.overlap:
        for site in SITES[:3]:
            wait(folder / f"{site}.ready")
    ids = sorted(range(args.samples), key=args.schedule.__getitem__)
    if not args.overlap:
        random.Random(42).shuffle(ids)
    records = {}

    def load(i):
        d = wait(folder / f"s{i}.json")
        ref = msgspec.convert(d["ref"], type=SampleRef)
        records[ref.id] = d
        return ref

    def plan(refs):
        if args.four_docs:
            return variable.plan_groups(refs, args)
        batch = StepBatch(samples=refs, trained_version=0, min_version=0)
        plans = prepare_batch(
            batch.samples,
            args.tokens,
            args.dp,
            sum,
            trained_version=batch.trained_version,
            min_version=batch.min_version,
            pad_to_multiple_of=2 * args.cp,
        )
        if sorted(p.samples[0].id for group in plans for p in group) != sorted(r.id for r in refs):
            raise ValueError("unexpected dummy or duplicate samples")
        return plans

    if not args.overlap:
        plans = plan([load(i) for i in ids])

    stats = variable.reference(plans, records, args) if args.four_docs else {}
    if args.four_docs:
        write(folder / f"{args.site}.packing", stats)
    processes = None
    if args.rank_processes:
        ctx = mp.get_context("spawn")
        shared = ctx.Array("d", len(LINKS))
        processes = cf.ProcessPoolExecutor(
            LOCAL_RANKS, mp_context=ctx, initializer=init_rank, initargs=(args, shared, ctx.Barrier(LOCAL_RANKS))
        )
        assert len(set(processes.map(warm_rank, range(LOCAL_RANKS)))) == LOCAL_RANKS

    first_read = None

    def measure(mode):
        nonlocal first_read
        ranks = range(args.cp)
        if args.trainers > 1:
            node = SITES.index(args.site) - 3
            ranks = range(node * LOCAL_RANKS, (node + 1) * LOCAL_RANKS)
            write(folder / f"{mode}-{args.site}.ready", True)
            for site in SITES[3:]:
                wait(folder / f"{mode}-{site}.ready")
            if node == 0:
                write(folder / f"{mode}.start", time.time() + 1)
            target = wait(folder / f"{mode}.start")
            time.sleep(max(0, target - time.time()))
        before_requests = Counter(pool.requests)
        before = Counter(pool.bytes)
        rx_path = Path("/sys/class/net") / os.getenv("R3_INTERFACE", "eth0") / "statistics/rx_bytes"
        rx_start = int(rx_path.read_text())
        begin = time.monotonic()
        wall = time.time()

        def submit(executor, groups):
            return [
                executor.submit(run_rank, args, pool, records, mode, dp, r, lane, g[lane :: args.inflight])
                for dp, g in enumerate(groups)
                for r in ([0] if mode == "root" else ranks)
                for lane in range(min(len(g), args.inflight))
            ]

        if processes:
            jobs = [
                processes.submit(read_process, args, records, mode, dp, r, g)
                for dp, g in enumerate(plans)
                for r in ([0] if mode == "root" else ranks)
            ]
            results = [job.result() for job in jobs]
            assert len({pid for _, _, pid, _ in results}) == len(jobs)
            times = [t for ts, _, _, _ in results for t in ts]
            counts = sum((c for _, c, _, _ in results), Counter())
            requests = sum((r for _, _, _, r in results), Counter())
            for site, size in counts.items():
                pool.bytes[site] += size
        else:
            with cf.ThreadPoolExecutor(LOCAL_RANKS * args.inflight) as executor:
                if args.overlap:
                    jobs = []
                    for i in range(0, len(ids), args.dp):
                        jobs.extend(submit(executor, plan([load(j) for j in ids[i : i + args.dp]])))
                else:
                    jobs = submit(executor, plans)
                times = [t for j in jobs for t in j.result()]
            counts = Counter(pool.bytes) - before
            requests = Counter(pool.requests) - before_requests
        seconds = time.monotonic() - begin
        expected = sum(args.lengths) * 320 // args.trainers
        required = expected * (args.cp if mode in ("full", "placed-full") else 1)
        if args.zstd:
            key = "zigzag_bytes_by_rank" if mode == "zigzag" else "whole_bytes_by_rank"
            required = sum(stats[key][r] for r in ranks)
        elif mode in ("whole", "whole-zigzag"):
            key = "whole_bytes_by_rank" if mode == "whole" else "zigzag_bytes_by_rank"
            required = sum(stats[key][r] for r in ranks)
        required += requests["field_bytes"]
        assert sum(counts.values()) == required, (dict(counts), required)
        assert len(times) == args.samples // (4 if args.four_docs else 1) * args.cp // args.trainers
        checks = (8 if "zigzag" in mode else 1) if args.four_docs else 2
        result = dict(
            mode=mode,
            requests=dict(requests),
            rx_bytes=int(rx_path.read_text()) - rx_start,
            seconds=seconds,
            read_bytes=dict(counts),
            verified=len(times) * checks,
            gib_s=expected / (2**30 * seconds),
            start=wall,
            finish=time.time(),
            request_ms=(np.percentile(times, [50, 95, 99]) * 1000).tolist(),
        )
        if args.trainers > 1:
            write(folder / f"{mode}-{args.site}.json", result)
            if node == 0:
                group = [wait(folder / f"{mode}-{s}.json") for s in SITES[3:]]
                begin = min(r["start"] for r in group)
                end = max(r["finish"] for r in group)
                total = sum((Counter(r["read_bytes"]) for r in group), Counter())
                result = dict(
                    mode=mode,
                    start=begin,
                    finish=end,
                    seconds=end - begin,
                    read_bytes=dict(total),
                    rx_bytes=sum(r["rx_bytes"] for r in group),
                    verified=sum(r["verified"] for r in group),
                    requests=dict(sum((Counter(r["requests"]) for r in group), Counter())),
                    gib_s=expected * args.trainers / (2**30 * (end - begin)),
                    host_seconds=[r["seconds"] for r in group],
                    start_skew_ms=(max(r["start"] for r in group) - begin) * 1000,
                )
        if args.site == "train":
            # Modes replay one publication. Keep setup once and avoid billing earlier
            # control reads to subsequent modes. Overlap starts before publication.
            if first_read is None:
                first_read = result["start"]
                result["e2e_s"] = result["finish"] - start
                result["e2e_basis"] = "wall"
            else:
                result["e2e_s"] = first_read - start + result["seconds"]
                result["e2e_basis"] = "shared_setup"
            result["first_read_offset_s"] = first_read - start
            write(folder / f"{mode}.json", result)
        if args.trainers > 1:
            wait(folder / f"{mode}.json")
        print(result, flush=True)

    for mode in ["routed"] if args.overlap else args.modes:
        measure(mode)
    if processes:
        processes.shutdown()
    if args.site != "train":
        return
    values = list(records.values())
    write(
        folder / "summary.json",
        dict(
            start=start,
            samples=len(values),
            tokens=None if args.four_docs else args.tokens,
            min_tokens=min(args.lengths),
            max_tokens=max(args.lengths),
            total_tokens=sum(args.lengths),
            chunks_per_cp=0 if args.unchunked else args.chunks_per_cp,
            manifest_bytes=sum(r["metadata_bytes"] for r in values),
            compression="zstd" if args.zstd else "none",
            zstd_workers=args.zstd_workers,
            encoded_bytes=sum(sum(r["frame_bytes"]) for r in values) if args.zstd else sum(args.lengths) * 320,
            **stats,
            cp=args.cp,
            dp=args.dp,
            pp=1,
            rank_processes=args.rank_processes,
            trainer_hosts=args.trainers,
            scheduled_window=args.window,
            first_write=min(d["begin"] for d in values) - start,
            last_write=max(d["begin"] for d in values) - start,
            last_commit=max(d["end"] for d in values) - start,
            put_ms=(np.percentile([d["end"] - d["ready"] for d in values], [50, 95, 99]) * 1000).tolist(),
        ),
    )
    write(folder / "done", True)


def main(args):
    folder, site = args.folder, args.site
    args.cp, args.dp = (4, 2) if args.trainers == 1 else (32, 1)
    sites = SITES[: 3 + args.trainers]
    if args.samples < 4 or args.samples % args.dp or args.tokens % (2 * args.cp):
        raise ValueError("need samples divisible by DP and sequence length divisible by 2*CP")
    args.lengths = variable.lengths(args.samples, args.tokens) if args.four_docs else [args.tokens] * args.samples
    rng = random.Random(42)
    args.schedule = [rng.random() * args.window for _ in range(args.samples)]
    ip = socket.gethostbyname(socket.gethostname())
    secret = (folder / "secret").read_bytes()
    if site in sites[3:]:
        pool = variable.MeasuredPool(
            "train", ip, 64 << 30, args.protocol, Shaper(), engines=args.engines, cache_bytes=6 << 30
        )
        server = None
    else:
        cfg = dict(
            site=site,
            target="train",
            capacity_mib=65536,
            compression="zstd" if args.zstd else "none",
            zstd_workers=args.zstd_workers,
            engines=args.engines,
            cp=1 if args.unchunked else args.cp,
            chunks_per_cp=1 if args.unchunked else args.chunks_per_cp,
            protocol=args.protocol,
            links=list(map(asdict, LINKS)),
            secret_file=str(folder / "secret"),
            peers={"local": None, "fast": None},
        )
        config_path = folder / f"{site}.cfg"
        write(config_path, cfg)
        os.environ["PRL_R3_CONFIG"] = str(config_path)
        server = PayloadServer(ip)
        pool = server.r3.publisher.pool
        pool.before_read = Shaper()
    service = relay((ip, 0), pool, secret)
    write(folder / f"{site}.peer", service.server_address)
    peers = {s: wait(folder / f"{s}.peer") for s in sites}
    if server:
        server.r3.publisher.peers = peers
    if site == "train":
        write(folder / "start", time.time() + 1)
    start = wait(folder / "start")
    if site in sites[3:]:
        consume(args, pool, start)
    else:
        produce(args, server, start)
    write(folder / f"{site}.released", True)
    for s in sites:
        wait(folder / f"{s}.released")
    service.shutdown()
    pool.drain()
    assert not pool.live and not pool.used
    write(folder / f"{site}.exit", dict(bytes=dict(pool.bytes), live=pool.used))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("site", choices=SITES)
    parser.add_argument("--trainers", type=int, choices=(1, 4), default=1)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=524288)
    parser.add_argument("--window", type=float, default=150)
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--inflight", type=int, default=2)
    parser.add_argument("--protocol", choices=["tcp", "rdma"], default="tcp")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["routed", "direct", "placed-full", "root"],
        choices=["routed", "direct", "root", "full", "zigzag", "placed-full", "whole", "whole-zigzag"],
    )
    parser.add_argument("--overlap", action="store_true")
    parser.add_argument(
        "--rank-processes", action="store_true", help="one CPU process per rank after the write barrier"
    )
    parser.add_argument("--four-docs", action="store_true", help="pack four unequal documents per microbatch")
    parser.add_argument("--chunks-per-cp", type=int, choices=[2, 3, 4, 8, 16], default=2)
    parser.add_argument(
        "--reference-cache", type=Path, help="private checksum cache keyed by reference hashes and packing"
    )
    parser.add_argument(
        "--zstd", action="store_true", help="compress each R3 storage chunk with checksummed zstd level 1"
    )
    parser.add_argument(
        "--unchunked", action="store_true", help="one physical R3 range per document, preserving consumer CP"
    )
    parser.add_argument("--zstd-workers", type=int, default=1, help="compression workers shared by one writer")
    args = parser.parse_args()
    if args.unchunked and (not args.four_docs or "whole-zigzag" in args.modes):
        parser.error("use --four-docs and omit whole-zigzag for one range per document")
    if args.zstd and (
        not args.four_docs or not args.rank_processes or set(args.modes) - {"routed", "direct", "zigzag"}
    ):
        parser.error("zstd needs --four-docs --rank-processes and explicit routed/direct/zigzag modes")
    if args.four_docs and (args.overlap or args.samples % 8):
        parser.error("four-doc mode requires a write barrier and a multiple of eight samples")
    if not args.four_docs and any(m.startswith("whole") for m in args.modes):
        parser.error("whole-chunk controls require --four-docs")
    if args.site not in SITES[: 3 + args.trainers]:
        parser.error("trainer number exceeds requested host count")
    if args.trainers == 4 and (not args.rank_processes or "root" in args.modes):
        parser.error("CP32 needs --rank-processes and explicit --modes without the single-host root emulation")
    if args.rank_processes and (args.overlap or args.engines % LOCAL_RANKS):
        parser.error("--rank-processes requires a write barrier and a multiple of 8 engines")
    if min(args.inflight, args.engines, args.tokens) <= 0 or args.window < 0:
        parser.error("invalid concurrency, token count or window")
    try:
        main(args)
    except BaseException as e:
        write(args.folder / f"{args.site}.failed", dict(type=type(e).__name__, error=str(e)[:250]))
        raise
