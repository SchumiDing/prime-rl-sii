"""Two 4-GPU hosts. Run four fresh torchrun invocations in order on a shared directory."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import msgspec
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import fully_shard

from prime_rl.configs.shared import ZMQTransportConfig
from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, TokenSupport
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.transports.batch.log import BatchLog
from prime_rl.transports.batch.types import RoutedExperts, SampleBody, SampleRef, SamplerSupport, StepBatch, TraceTensor
from prime_rl.transports.payload import RolloutStore, StoreWriter
from prime_rl.transports.r3p2p.durable import atomic
from prime_rl.transports.r3p2p.placement import Client
from prime_rl.transports.r3p2p.runtime import new_pool
from prime_rl.transports.r3p2p.tensors import as_tensor
from prime_rl.transports.r3p2p.transport import relay

N, WIDTH, VOCAB = 32768, 128, 2048
CP = 8


def sample(step):
    rng = np.random.default_rng(8120 + step)
    tok = rng.integers(0, VOCAB, N, dtype=np.int32)
    mask = np.ones(N, np.bool_).tobytes()
    # Distinct choices from eight disjoint ranges in every top-k row.
    routes = rng.integers(32, size=(N, 40, 8), dtype=np.uint8) + 32 * np.arange(8, dtype=np.uint8)
    counts = rng.integers(8, 25, size=N, dtype=np.int32)
    counts[0] = 0
    offsets = np.repeat(np.cumsum(counts, dtype=np.int32) - counts, counts)
    pos = np.arange(offsets.size, dtype=np.int32) - offsets
    ids = (np.repeat(tok, counts) + pos) % VOCAB
    logits = -pos.astype(np.float32) / 8
    norm = np.log(np.cumsum(np.exp(-np.arange(24, dtype=np.float32) / 8)))
    refs = logits - np.repeat(norm[counts - 1], counts)
    enc = (rng.standard_normal((N, WIDTH), dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return SampleBody(
        tok.tobytes(),
        mask,
        mask,
        (-norm[counts - 1]).tobytes(),
        np.full(N, step - 1, np.int32).tobytes(),
        routed_experts=RoutedExperts(routes.tobytes(), list(routes.shape), "uint8"),
        sampler_support=SamplerSupport(ids.tobytes(), counts.tobytes(), mask, refs.tobytes()),
        trace_tensors={
            "encoder_states": TraceTensor(enc.tobytes(), [N, WIDTH], "bfloat16"),
            "candidate_logits": as_tensor(logits, counts=counts, alignment="label"),
        },
        advantages=rng.standard_normal(N, dtype=np.float32).tobytes(),
    )


def report(path, value):
    atomic(path, json.dumps(value, sort_keys=True).encode())


def settings(root, hosts, port):
    links = [("source", "train", 2.0), ("source", "relay", 0.1), ("relay", "train", 0.1)]
    return dict(
        site="source",
        target="train",
        cp=CP,
        capacity_mib=4,
        protocol="tcp",
        compression="zstd",
        zstd_workers=4,
        peers={"relay": [hosts[4], port + 1]},
        master=[hosts[0], port],
        secret_file=str(root / "secret"),
        offload_path=str(root / "gpfs"),
        offload_rank="writer",
        offload_on_evict=False,
        offload_staging_mib=1,
        offload_read_mib_s=50,
        offload_latency_ms=10,
        restore_workers=4,
        restore_timeout_s=60,
        links=[dict(src=a, dst=b, latency_ms=t, mib_s=10000) for a, b, t in links],
    )


def master(path, cfg, port):
    base = Path(os.environ["MC_MASTER_HOME"])
    env = dict(
        os.environ,
        MC_R3_CONFIG=str(path),
        PYTHONHOME=str(base),
        LD_LIBRARY_PATH=str(base / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        PYTHONPATH=os.environ["PYTHONPATH"].split(":")[0],
    )
    proc = subprocess.Popen(
        [
            str(base / "mooncake_master"),
            "--rpc_address=127.0.0.1",
            f"--port={port + 2}",
            f"--metrics_port={port + 3}",
            "--rpc_thread_num=2",
        ],
        env=env,
    )
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError("placement master exited")
        try:
            probe = Client(cfg["master"], Path(cfg["secret_file"]).read_bytes(), "monitor", 1)
            return proc, probe
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("placement master")


def sha(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        if hasattr(t, "to_local"):
            t = t.to_local()
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fingerprint(model, opt):
    moments = [v for p in model.parameters() for _, v in sorted(opt.state[p].items()) if torch.is_tensor(v)]
    return {"parameters": sha(*model.parameters()), "adamw": sha(*moments)}


def checkpoint(directory, model, opt, load=False):
    state, optim = get_state_dict(model, opt)
    parts = {"model": state, "optimizer": optim}
    if load:
        dcp.load(parts, checkpoint_id=directory)
        set_state_dict(model, opt, model_state_dict=state, optim_state_dict=optim)
    else:
        dcp.save(parts, checkpoint_id=directory)
    dist.barrier()
    assert (directory / ".metadata").is_file()


def features(batch, rank):
    width = N // CP
    a, b = rank * width, (rank + 1) * width
    support = (
        TokenSupport(
            batch["support_ids"], batch["support_offsets"], batch["support_replayed"], batch["support_logprobs"]
        )
        .shift_left()
        .rows(a, b)
    )
    routes = batch["routed_experts"][0]
    enc = batch["trace_tensors"]["encoder_states"][0]
    logits = batch["trace_tensors"]["candidate_logits"].reshape(-1)
    assert routes.shape == (width, 40, 8) and enc.shape == (width, WIDTH)
    assert logits.shape == support.logprobs.shape
    local = [batch[name][0].roll(-1)[a:b] for name in ("input_ids", "advantages", "inference_logprobs")]
    digest = sha(routes, enc, logits, support.ids, support.offsets, support.logprobs, support.replayed, *local)
    return (routes, enc, logits, support, *local), digest


def train_step(data, model, opt, head, table, device):
    routes, enc, logits, support, labels, advantages, old = data
    offsets = 256 * torch.arange(40, device=device).view(1, 40, 1)
    ids = (routes.to(device).long() + offsets).flatten(1)
    routed = nn.functional.embedding_bag(ids, table, mode="mean")
    hidden = model(torch.cat((enc.to(device).float(), routed), dim=1))
    s = support.to(device)
    out = head(
        hidden.bfloat16()[None],
        labels=labels.to(device)[None],
        temperature=torch.ones(1, len(labels), device=device),
        support=s,
    )
    ratio = torch.exp(out["logprobs"].reshape(-1) - old.to(device))
    adv = advantages.to(device)
    surrogate = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    aux = (logits.to(device).exp() * (out["support_logprobs"] - s.logprobs).square()).mean()
    loss = surrogate[s.replayed].mean() + 0.001 * aux
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    return loss.item()


def run(args, rank, device, hosts, proc):
    root = args.root / ("control" if args.phase == 0 else "resumed")
    folder = args.root / f"phase-{args.phase}"
    folder.mkdir(exist_ok=True, parents=True)
    root.mkdir(exist_ok=True, parents=True)
    cfg = settings(root, hosts, args.port)
    if rank == 0:
        if not Path(cfg["secret_file"]).exists():
            atomic(root / "secret", os.urandom(32))
        report(folder / "source.json", cfg)
        child, probe = master(folder / "source.json", cfg, args.port)
        proc.append(child)
        print("MASTER_READY", args.phase, probe.epoch, flush=True)
    dist.barrier()
    if rank == 4:
        staging = new_pool(dict(cfg, site="relay", capacity_mib=2), staging=True)
        server = relay(tuple(cfg["peers"]["relay"]), staging, (root / "secret").read_bytes())
    dist.barrier()
    log = BatchLog(root)
    if rank == 0:
        os.environ["PRL_R3_CONFIG"] = str(folder / "source.json")
        started = time.monotonic()
        source = RolloutStore(folder / "worker", hosts[0])
        store = source.durable
        startup = time.monotonic() - started
        if args.phase in (0, 1):
            writer = StoreWriter(source.directory, source.url)
            for step in range(1, 4):
                writer.put(str(step), msgspec.msgpack.encode(sample(step)))
            report(root / "original.json", source.url)
        for key in store.records:
            body = msgspec.msgpack.decode(store.get(key), type=SampleBody)
            assert body == sample(int(key))
        print("STORE_READY", args.phase, round(startup, 4), list(store.records), flush=True)
    dist.barrier()
    start = 1 if args.phase < 2 else 2
    stop = 3 if args.phase in (0, 3) else 2
    path = folder / f"train-{rank}.json"
    report(path, dict(cfg, site="train", capacity_mib=128, offload_rank=f"trainer-{rank}"))
    os.environ["PRL_R3_CONFIG"] = str(path)
    loader = DataLoader(
        root,
        start,
        1,
        ZMQTransportConfig(host=hosts[0], port=args.port + 4, retain=True),
        N,
        CP,
        sum,
        cp_rank=rank,
        cp_size=CP,
    )
    torch.manual_seed(409)
    model = nn.Sequential(
        nn.Linear(WIDTH + 64, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512)
    ).to(device)
    fully_shard(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    torch.manual_seed(503)
    table = torch.randn(40 * 256, 64, device=device)
    head = FusedOutputLinear(512, VOCAB, chunk_size=1024).to(device=device, dtype=torch.bfloat16)
    head.requires_grad_(False)
    if start == 2:
        checkpoint(root / "ckpt-1", model, opt, True)
        saved = json.loads((args.root / "phase-1" / f"step-1-{rank}.json").read_text())
        assert fingerprint(model, opt) == saved["state"], "restored model or AdamW mismatch"
    dist.barrier()
    results = []
    # A retained batch may be prefetched before wait_for_batch starts.
    before = Counter()
    for step in range(start, stop + 1):
        key = str(step)
        if rank == 0:
            initial = Counter()
            for lease in store.resident.get(key, []):
                for i, region in lease.regions.items():
                    if i < CP * 2:
                        initial[region["site"]] += 1
            initial["disk"] = CP * 2 - sum(initial.values())
            print("FRAME_SITES", step, dict(initial), flush=True)
            if args.phase == 3 and step == 2:
                assert initial["disk"] == CP * 2
            else:
                assert all(initial[k] > 0 for k in ("source", "relay", "disk")), initial
            if args.phase >= 2 and step == 2:
                assert log.read(step) is not None
            else:
                ref = SampleRef(
                    json.loads((root / "original.json").read_text()),
                    key,
                    N,
                    "math",
                    f"trace-{step}",
                    0,
                    1.0,
                    policy_start=step - 1,
                    routed_shape=[40, 8],
                    routed_dtype="uint8",
                )
                log.write(step, msgspec.msgpack.encode(StepBatch([ref], step - 1, step - 1)))
                log.publish(step)
        dist.barrier()
        t = time.monotonic()
        loader.wait_for_batch()
        batches = loader.get_batch()
        if loader.fetch_error:
            raise loader.fetch_error
        assert not loader.failed_micro_batches and len(batches) == 1
        x, digest = features(batches[0], rank)
        dist.barrier()
        if rank == 0:
            loader.fetched_payloads()
            assert key not in store.resident and key in store.records
            if step < 3:
                assert store.resident.get(str(step + 1))
        dist.barrier()
        entry = dict(
            step=step, input=digest, fetch_s=time.monotonic() - t, read=dict(Counter(loader.reader.pool.bytes) - before)
        )
        before = Counter(loader.reader.pool.bytes)
        if args.phase > 0:
            baseline = json.loads((args.root / "phase-0" / f"step-{step}-{rank}.json").read_text())
            assert entry["input"] == baseline["input"], "replay tensors differ"
        if not (args.phase == 1 and step == 2):
            entry["loss"] = train_step(x, model, opt, head, table, device)
            dist.barrier()
            if rank == 0:
                loader.release_payloads()
                assert store.records[key]["step"] == step
            dist.barrier()
            entry["state"] = fingerprint(model, opt)
            if args.phase > 0:
                assert abs(entry["loss"] - baseline["loss"]) < 1e-6, (entry["loss"], baseline["loss"])
                assert entry["state"] == baseline["state"], "optimizer or model state differs"
            if step == 1 or step == 3:
                checkpoint(root / f"ckpt-{step}", model, opt)
                loader.commit(step, release=rank == 0)
                if rank == 0:
                    log.prune(step)
                    assert key not in store.records
                dist.barrier()
        if rank == 0:
            entry.update(frames=dict(initial), pending=list(store.records))
            print("TRAIN_STEP", args.phase, entry, flush=True)
        report(folder / f"step-{step}-{rank}.json", entry)
        results.append(step)
    dist.barrier()
    if rank == 0:
        stats = probe.call("stats")
        if args.phase in (0, 3):
            assert not store.records and not list(store.objects.iterdir()) and not any(stats["used"].values())
        else:
            assert list(store.records) == ["2", "3"]
            assert store.records["2"]["state"] == ("fetched" if args.phase == 1 else "trained")
        report(
            folder / "complete.json",
            dict(
                phase=args.phase,
                steps=results,
                charged=sum(stats["used"].values()),
                startup_s=startup,
                epoch=probe.epoch,
                pending=list(store.records),
            ),
        )
        print("PHASE_OK", args.phase, flush=True)
    dist.barrier()
    if rank == 4:
        server.shutdown()
        server.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", type=int, choices=range(4))
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=240), device_id=device)
    rank = dist.get_rank()
    assert dist.get_world_size() == CP
    hosts = [None] * CP
    dist.all_gather_object(hosts, os.environ["PRL_NODE_IP"])
    assert len(set(hosts)) == 2
    proc = []
    try:
        run(args, rank, device, hosts, proc)
    finally:
        if proc:
            proc[0].terminate()
            proc[0].wait(timeout=15)
    dist.destroy_process_group()
    # The previous producer and its registrations cannot serve the next invocation.
    os._exit(0)


if __name__ == "__main__":
    main()
