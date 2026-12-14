"""Three-host FSDP / Mooncake RoCE benchmark, one process per host, shared workdir."""

import json
import os
import sys
import time
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from rails import delta, rail_arms, selector, snapshot

from prime_rl.transports.batch.types import RoutedExperts
from prime_rl.transports.r3p2p.layout import Layout
from prime_rl.transports.r3p2p.qos import ReadPacer, configure
from prime_rl.transports.r3p2p.runtime import Writer, new_pool
from prime_rl.transports.r3p2p.transport import Region, select

NODE = int(sys.argv[1])
RUN = int(sys.argv[2])
DIR = Path(f"batch-{RUN}")
DIR.mkdir(exist_ok=True)
OPT = json.loads(Path(f"params-{RUN}.json").read_text())
NG = OPT.get("ng", 4)
W = NG * 2
N = 524288
ROW = 40 * 8
B = N * ROW // W
NOW = time.perf_counter


def save(key, value):
    p = DIR / f"{key}.json"
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(value))
    t.replace(p)


def wait(key, limit=240):
    p = DIR / f"{key}.json"
    end = NOW() + limit
    while not p.exists():
        if (DIR / "cancel").exists():
            raise RuntimeError("incomplete generation")
        if NOW() > end:
            raise TimeoutError(key)
        time.sleep(0.2)
    return json.loads(p.read_text())


def base_config(site):
    return dict(
        site=site,
        preallocate_source=OPT.get("slab", False),
        protocol=OPT.get("protocol", "rdma"),
        target="train",
        capacity_mib=OPT.get("capacity_mib", 8192),
        cache_mib=256,
        cp=W,
        chunks_per_cp=4,
        links=[dict(src="source", dst="train", latency_ms=0.1, mib_s=44000)],
    )


def config(site):
    cfg = base_config(site)
    if OPT.get("master"):
        from controller import settings

        cfg.update(settings())
    return cfg


def transmitted():
    """InfiniBand port counters count four-byte units and include other host traffic."""
    result = {}
    for path in Path("/sys/class/infiniband").glob("*/ports/1/counters/port_xmit_data"):
        try:
            result[path.parents[3].name] = int(path.read_text()) * 4
        except OSError as exc:
            print("Port counter unavailable", path, exc, flush=True)
    return result


def source():
    rng = np.random.default_rng(42)
    writer = Writer(config("source"))
    x = rng.integers(0, 256, size=(N, 40, 8), dtype=np.uint8)
    from types import SimpleNamespace

    pins, meta = writer.put(SimpleNamespace(routed_experts=RoutedExperts(x.tobytes(), list(x.shape), "uint8")))
    import zlib

    before = transmitted()
    save("source", dict(meta=meta, crc=[zlib.crc32(a) for a in np.split(x, W)]))
    print("QOS source ready", writer.publisher.pool.used)
    if OPT.get("replay"):
        from replay import replay_source

        replay_source(writer)
    for node in range(2):
        wait(f"done-{node}", 1200)
    writer.release(pins)
    save("transmitted", {hca: end - before[hca] for hca, end in transmitted().items() if hca in before})
    print("QOS source released")


def pump(rank, pipe):
    import zlib

    source = wait("source")
    m = source["meta"]
    pool = new_pool(config("train"))
    regs = select(Layout(**m["layout"]), [Region(**r) for r in m["source"]], 0, [(rank * N // W, (rank + 1) * N // W)])
    buf = np.empty(B, dtype=np.uint8)
    key, dst = pool.keep(buf)

    def read():
        pool.read_into(dst, regs)

    read()
    assert zlib.crc32(buf) == source["crc"][rank]
    pipe.send("ready")
    while True:
        mode, quota, rate = pipe.recv()
        if mode == "end":
            break
        pipe.send("armed")
        assert pipe.recv() == "go"
        pool.before_read = ReadPacer(rate / (1 << 20)) if rate else None
        start = NOW()
        n = 0
        while n < quota if quota else not pipe.poll():
            read()
            n += 1
        elapsed = NOW() - start
        assert pipe.recv() in ("stop", "stop_after_quota")
        assert zlib.crc32(buf) == source["crc"][rank]
        pipe.send((n, elapsed))
    pool.release(key)


def trainer(rank):
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision

    local = rank % NG
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", rank=rank, world_size=W, device_id=device, timeout=timedelta(seconds=120))
    torch.manual_seed(42)

    def sync():
        torch.cuda.synchronize()
        dist.barrier(device_ids=[local])
        torch.cuda.synchronize()

    def collect(o):
        out = [None] * W
        dist.all_gather_object(out, o)
        return out

    def model(pg):
        torch.manual_seed(71)
        mixed = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
        layers = []
        for _ in range(8):
            block = nn.Sequential(
                nn.LayerNorm(2048), nn.Linear(2048, 4096, bias=False), nn.SiLU(), nn.Linear(4096, 2048, bias=False)
            ).to(device)
            layers.append(FSDP(block, device_id=device, process_group=pg, mixed_precision=mixed))
        network = nn.Sequential(*layers)
        return network, torch.optim.SGD(network.parameters(), lr=0.0001, foreach=True)

    def step(net, x):
        network, opt = net
        opt.zero_grad(set_to_none=True)
        out = network(x)
        loss = out.float().square().mean()
        loss.backward()
        opt.step()
        return loss.detach()

    if OPT.get("replay"):
        from replay import replay_train

        replay_train(rank, model, sync, collect, device)
        dist.destroy_process_group()
        return
    ctx = get_context("spawn")
    pipe, other = ctx.Pipe()
    p = ctx.Process(target=pump, args=(rank, other), daemon=True)
    p.start()
    other.close()
    assert pipe.poll(100) and pipe.recv() == "ready"
    sync()
    tc = OPT.get("tc", 186)
    nets = {}
    groups = [(False, 0), (True, 0)]
    if OPT.get("protocol") != "tcp":
        groups.extend([(False, tc), (True, tc)])
    if OPT.get("rail_test"):
        groups = [(False, tc)]
        if OPT.get("compare_streams"):
            groups.append((True, tc))
    for high, tag in groups:
        opts = dist.ProcessGroupNCCL.Options(is_high_priority_stream=high)
        opts.config.traffic_class = tag
        pg = dist.new_group(backend="nccl", pg_options=opts, timeout=timedelta(seconds=90))
        nets[high, tag] = model(pg)
        if rank == 0:
            print("QOS group", high, tag, pg.options if hasattr(pg, "options") else "created")
    x = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
    x.requires_grad_(True)
    for net in nets.values():
        for _ in range(5):
            x.grad = None
            step(net, x)
    sync()
    iters = OPT.get("steps", 30)
    results = []

    percentages = OPT.get("fixed_pacing_pct", [])
    if any(type(v) is not int or not 0 < v < 100 for v in percentages) or len(set(percentages)) != len(percentages):
        raise ValueError("fixed_pacing_pct requires unique integer percentages in (0, 100)")
    limits = {f"both-{v}pct": v / 100 for v in percentages}

    def measure(mode, rep, quota=0, rate=0):
        key = (mode in ("high", "both"), tc if mode in ("tc", "both") else 0)
        if OPT.get("rail_test"):
            key = (mode in ("both", "high-solo"), tc)
        net = nets[(True, tc) if mode in limits else key]
        moving = mode not in ("solo", "high-solo")
        if moving:
            pipe.send((mode, quota, rate))
            assert pipe.recv() == "armed"
        sync()
        t = NOW()
        if moving:
            pipe.send("go")
        times = []
        if mode == "rdma":
            time.sleep(2.0)
            loss = torch.tensor(0.0)
        else:
            for _ in range(iters):
                x.grad = None
                begin = NOW()
                loss = step(net, x)
                torch.cuda.synchronize()
                times.append((NOW() - begin) * 1e3)
        train = NOW() - t
        if moving:
            if quota:
                # Wait for the fixed payload before closing the read window.
                pipe.send("stop_after_quota")
            else:
                pipe.send("stop")
            n, secs = pipe.recv()
        else:
            n, secs = 0, 0
        elapsed = NOW() - t
        vals = collect((train, n, secs, times, elapsed, float(loss)))
        worst = max(v[0] for v in vals)
        wall = max(v[4] for v in vals)
        read_s = max(v[2] for v in vals)
        count = sum(v[1] for v in vals)
        ts = np.max([v[3] for v in vals], axis=0) if times else [0]
        row = dict(
            mode=mode,
            rep=rep,
            quota=quota,
            steps=iters,
            step_ms=1000 * worst / iters,
            p95=float(np.percentile(ts, 95)),
            train_s=worst,
            e2e_s=wall,
            gbps=count * B / max(read_s, 1e-9) / 1e9,
            read_s=read_s,
            reads=count,
            loss=vals[0][-1],
        )
        assert np.isfinite(row["loss"])
        results.append(row)
        if not rank:
            print("QOS result", json.dumps(row))
            save("results", results)
        return row

    def probe(mode):
        if not OPT.get("rail_test"):
            return measure(mode, -1)
        sync()
        before = snapshot() if local == 0 else None
        row = measure(mode, -1)
        if local == 0:
            save(f"probe-{mode}-{NODE}", delta(before, snapshot()))
        sync()
        return row

    only = probe("rdma")
    solo = probe("solo")
    if OPT.get("rail_test") and OPT.get("compare_streams"):
        probe("high-solo")
    quota = max(1, round(only["gbps"] * 1e9 * solo["train_s"] * 0.85 / (B * W)))
    quota = OPT.get("quota", quota)
    for i in range(OPT.get("repeats", 3)):
        if OPT.get("rail_test"):
            for mode, count in rail_arms(quota, OPT.get("compare_streams"), i):
                measure(mode, i, count)
            continue
        modes = ["solo", "default", "high", "tc", "both", "paced"]
        if OPT.get("protocol") == "tcp":
            modes = ["solo", "default", "high", "paced"]
        if i % 2:
            modes.reverse()
        modes = modes[i % len(modes) :] + modes[: i % len(modes)]
        for mode in modes:
            measure(mode, i, rate=only["gbps"] * 1e9 * 0.55 / W if mode == "paced" else 0)
        if OPT.get("fixed", True):
            fixed = ["default", "high", "tc", "both", "paced", *limits]
            if i % 2:
                fixed.reverse()
            for mode in fixed:
                if OPT.get("protocol") == "tcp" and (mode in ("tc", "both") or mode in limits):
                    continue
                fraction = 0.55 if mode == "paced" else limits.get(mode, 0)
                measure(mode, i, quota, rate=only["gbps"] * 1e9 * fraction / W)
    pipe.send(("end", 0, 0))
    p.join(15)
    assert p.exitcode == 0
    sync()
    dist.destroy_process_group()


def host_addr(i):
    if "hosts" in OPT:
        return OPT["hosts"][i]
    doc = json.loads(Path(f"host.{i}.json").read_text())
    import ipaddress

    gid = next(h["gids"]["3"] for h in doc["cards"] if h["hca"] == "mlx5_bond_0")
    return str(ipaddress.IPv6Address(gid).ipv4_mapped)


def launch():
    if OPT.get("fresh", False):
        os.environ["MC_DISABLE_METACACHE"] = "1"
    os.environ["PRL_NODE_IP"] = host_addr(NODE)
    print("QOS IP", NODE, host_addr(NODE), flush=True)
    hca = OPT.get("devices", ["mlx5_0"] * 3)[NODE]
    # Explicit process-group options drive the comparison, including the normal-stream arm.
    os.environ["TORCH_NCCL_HIGH_PRIORITY"] = "0"
    settings = {"trace_tc": OPT.get("trace_tc", 0)}
    if "training_fifo_tc" in OPT:
        settings["training_fifo_tc"] = OPT["training_fifo_tc"]
    settings["trace_devices"] = hca
    if "training_hcas" in OPT and "training_hca" in OPT:
        raise ValueError("Choose one training HCA selector")
    settings["training_hca"] = selector(OPT.get("training_hcas", [OPT.get("training_hca", hca)]))
    configure({"qos": settings}, training=True)
    configure({"qos": settings})
    os.environ.update(
        NCCL_NET="IB",
        NCCL_IB_GID_INDEX="3",
        MC_GID_INDEX="3",
        NCCL_IB_DISABLE="0",
        NCCL_DEBUG="INFO",
        NCCL_DEBUG_SUBSYS="NET",
        NCCL_CROSS_NIC="0",
    )
    if OPT.get("replay"):
        os.environ["NCCL_IB_TC"] = str(OPT["tc"])
    else:
        os.environ.pop("NCCL_IB_TC", None)
    os.environ.pop("NCCL_IB_SL", None)
    if OPT.get("protocol") == "tcp":
        os.environ.update(
            NCCL_NET="Socket",
            NCCL_IB_DISABLE="1",
            NCCL_SOCKET_IFNAME="=eth0",
            NCCL_SOCKET_NTHREADS="2",
            NCCL_NSOCKS_PERTHREAD="4",
        )
    save(
        f"qos-{NODE}",
        {
            key: os.getenv(key)
            for key in (
                "NCCL_IB_HCA",
                "NCCL_IB_TC",
                "NCCL_IB_FIFO_TC",
                "TORCH_NCCL_HIGH_PRIORITY",
                "MC_IB_TC",
                "PRL_MOONCAKE_RDMA_DEVICES",
            )
        },
    )
    if NODE == 2:
        source()
    else:
        os.environ.update(MASTER_ADDR=host_addr(0), MASTER_PORT=str(24100 + RUN))
        ctx = get_context("spawn")
        processes = [ctx.Process(target=trainer, args=(NODE * NG + r,)) for r in range(NG)]
        for p in processes:
            p.start()
        for p in processes:
            p.join()
        assert all(p.exitcode == 0 for p in processes)
        save(f"done-{NODE}", True)


if __name__ == "__main__":
    from controller import master

    # Image pulls can stagger host startup by minutes. Start the shorter
    # communicator and reader timeouts only after all launchers arrive.
    save(f"arrived-{NODE}", True)
    deadline = NOW() + OPT.get("arrival_timeout_s", 900)
    for node in range(3):
        wait(f"arrived-{node}", deadline - NOW())

    def execute():
        if OPT.get("rail_test"):
            before = snapshot()
        with master():
            launch()
        if OPT.get("rail_test"):
            save(f"traffic-{NODE}", delta(before, snapshot()))

    if OPT.get("broadcast"):
        from weights import run

        run(execute)
    else:
        execute()
