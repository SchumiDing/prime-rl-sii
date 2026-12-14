"""End-to-end rollout publication through synchronized FSDP updates."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import msgspec
import numpy as np
from bench import OPT, RUN, W, config, host_addr, save

from prime_rl.transports.batch.types import RoutedExperts, SampleBody, SamplerSupport
from prime_rl.transports.r3p2p.runtime import Reader, detach, new_pool
from prime_rl.transports.r3p2p.tensors import as_tensor

T = OPT.get("tokens", 131072)
S = OPT.get("steps", 8)
D = OPT.get("encoder_width", 256)
L = T // W
VOCAB = 2048
assert T % W == 0 and 2048 % D == 0
now = time.perf_counter


def coordinator(server):
    from torch.distributed import TCPStore

    return TCPStore(host_addr(2), 25300 + RUN, W + 1, server, timeout=timedelta(seconds=65))


def make_sample(i):
    rng = np.random.default_rng(42 + i)
    tokens = rng.integers(VOCAB, size=T, dtype=np.int32)
    yes = np.ones(T, np.bool_).tobytes()
    routes = rng.integers(256, size=(T, 40, 8), dtype=np.uint8)
    # Unique expert IDs within each top-8 row, with a random starting offset.
    routes[:, :, 1:] = routes[:, :, :1] + np.arange(1, 8, dtype=np.uint8)
    counts = rng.integers(8, 25, size=T, dtype=np.int32)
    counts[0] = 0
    entries = np.repeat(tokens, counts)
    positions = np.arange(entries.size, dtype=np.int32) - np.repeat(counts.cumsum(dtype=np.int32) - counts, counts)
    ids = (entries + positions) % VOCAB
    logits = -positions.astype(np.float32) / 8
    refs = logits - np.repeat(np.log(np.cumsum(np.exp(-np.arange(24, dtype=np.float32) / 8)))[counts - 1], counts)
    support = SamplerSupport(ids.tobytes(), counts.tobytes(), yes, refs.tobytes())
    # Preserve the upper 16 bits of normal FP32 draws as BF16.
    enc = (rng.standard_normal((T, D), dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    from prime_rl.transports.batch.types import TraceTensor

    extras = {
        "encoder_states": TraceTensor(enc.tobytes(), [T, D], "bfloat16"),
        "candidate_logits": as_tensor(logits, counts=counts, alignment="label"),
    }
    return SampleBody(
        tokens.tobytes(),
        yes,
        yes,
        (-np.log(np.maximum(1, counts)).astype(np.float32)).tobytes(),
        bytes(4 * T),
        routed_experts=RoutedExperts(routes.tobytes(), list(routes.shape), "uint8"),
        sampler_support=support,
        trace_tensors=extras,
        advantages=rng.standard_normal(T, dtype=np.float32).tobytes(),
    )


def cases():
    modes = OPT.get("modes", ["full", "raw1", "raw2N", "raw4N", "zstd1", "zstd4N"])
    if OPT.get("compare_streams"):
        modes = [prefix + m for m in modes for prefix in ("", "high-")]
        yield -1, "high-raw4N", 3
    yield -1, "raw4N", 3
    for i in range(OPT.get("repeats", 3)):
        order = modes if i % 2 == 0 else modes[::-1]
        shift = i // 2
        for m in order[shift:] + order[:shift]:
            yield i, m, S


def replay_source(writer):
    from prime_rl.transports.r3p2p.runtime import FrameCompressor

    store = coordinator(True)
    writer.compressor = FrameCompressor(OPT.get("zstd_workers", 4))
    samples = [make_sample(i) for i in range(max(S, 3))]
    print("REPLAY source prepared", T, D, S, flush=True)
    receipts = []
    for k, (rep, mode, count) in enumerate(cases()):
        writer.cp = W if mode.endswith("N") else 1
        writer.chunks_per_cp = int("".join(ch for ch in mode if ch.isdigit())) if mode.endswith("N") else 1
        writer.codec = writer.support_codec = "zstd" if mode.removeprefix("high-").startswith("zstd") else "none"
        pins = []
        store.get(f"ready{k}")
        before = writer.publisher.pool.used
        t = now()
        for j, body in enumerate(samples[:count]):
            keys, m = writer.put(body)
            pins.append(keys)
            store.set(f"m{k}-{j}", msgspec.msgpack.encode((detach(body, m), m)))
        write = now() - t
        store.get(f"trained{k}")
        end = now() - t
        row = dict(
            mode=mode, rep=rep, steps=count, write_s=write, e2e_s=end, registered=writer.publisher.pool.used - before
        )
        receipts.append(row)
        save("publisher", receipts)
        print("REPLAY publisher", row, flush=True)
        for keys in pins:
            writer.release(keys)
        assert writer.publisher.pool.used == before
        store.set(f"released{k}", b"1")
    store.get("final")


def replay_train(rank, model, sync, collect, device):
    import torch
    import torch.distributed as dist

    from prime_rl.trainer.models.layers.lm_head import FusedOutputLinear, TokenSupport

    store = coordinator(False)
    pool = new_pool(config("train"))
    pools = {False: dist.group.WORLD}
    if OPT.get("compare_streams"):
        for high in (False, True):
            options = dist.ProcessGroupNCCL.Options(is_high_priority_stream=high)
            pools[high] = dist.new_group(backend="nccl", pg_options=options)

    first = None
    results = []

    def tensor(raw, dtype):
        return torch.frombuffer(bytearray(raw), dtype=dtype)

    def load(k, j, mode):
        full = mode == "full"
        blob = store.get(f"m{k}-{j}")
        body, m = msgspec.msgpack.decode(blob, type=tuple[SampleBody, dict])
        reader = Reader(pool, 0, 1) if full else Reader(pool, rank, W)
        body = reader.with_fields(body, m, T)
        route = None
        if mode != "leader2N" or rank == 0:
            read_r3 = Reader(pool, 0, 1) if mode in ("leader2N", "naive2N") else reader
            raw, shape, _ = read_r3.packed([T], 0, [m])
            route = tensor(raw, torch.uint8).view(*shape)
            if mode != "leader2N" and read_r3.cp == 1:
                route = route[rank * L : (rank + 1) * L]
        s = reader.packed_support([T], 0, [m])
        ex = reader.packed_tensors([T], 0, [m])
        a = rank * L if full else 0
        enc = tensor(ex["encoder_states"].raw, torch.bfloat16).view(-1, D)[a : a + L].contiguous()
        offsets = np.zeros(T + 1, np.int64)
        np.cumsum(np.frombuffer(s.counts, np.int32), out=offsets[1:])
        support = (
            TokenSupport(
                tensor(s.ids, torch.int32),
                torch.from_numpy(offsets),
                tensor(s.replayed, torch.bool),
                tensor(s.logprobs, torch.float32),
            )
            .shift_left()
            .rows(rank * L, (rank + 1) * L)
        )
        candidate = ex["candidate_logits"]
        cs = np.frombuffer(candidate.counts, np.int32)
        i = int(cs[:a].sum())
        end = i + int(cs[a : a + L].sum())
        logs = tensor(candidate.raw, torch.float32)[i:end]
        assert np.array_equal(support.offsets.diff().numpy(), cs[a : a + L])
        labels = tensor(body.token_ids, torch.int32).roll(-1)[rank * L : (rank + 1) * L].long()
        advantages = tensor(body.advantages, torch.float32).roll(-1)[rank * L : (rank + 1) * L]
        old = tensor(body.logprobs, torch.float32).roll(-1)[rank * L : (rank + 1) * L]
        return route, enc, support, logs, labels, advantages, old

    with ThreadPoolExecutor(2) as workers:
        for k, (rep, mode, count) in enumerate(cases()):
            pg = pools[mode.startswith("high-")]
            replay_mode = mode.removeprefix("high-")
            network, opt = model(pg)
            torch.manual_seed(321)
            head = FusedOutputLinear(2048, VOCAB, chunk_size=2048).to(device=device, dtype=torch.bfloat16)
            head.requires_grad_(False)
            # Train the routed expert features with the backbone. One lookup per routed layer and choice.
            expert = torch.nn.EmbeddingBag(40 * 256, 64, mode="mean").to(device)
            expert = torch.distributed.fsdp.FullyShardedDataParallel(expert, device_id=device, process_group=pg)
            opt.add_param_group(dict(params=expert.parameters()))
            offset = 256 * torch.arange(40, device=device, dtype=torch.long).view(1, 40, 1)
            before = sum(pool.bytes.values())
            sync()
            if rank == 0:
                store.set(f"ready{k}", b"1")
            pending = {}
            t0 = now()
            stalled = 0
            losses = []
            replay_ids = []
            digest = hashlib.sha256()
            window = OPT.get("window", 2)
            for j in range(count):
                for q in range(j, min(count, j + window)):
                    if q not in pending:
                        pending[q] = workers.submit(load, k, q, replay_mode)
                t = now()
                r, enc, support, logs, labels, adv, old = pending.pop(j).result()
                stalled += now() - t
                if replay_mode == "leader2N":
                    local = torch.empty((L, 40, 8), dtype=torch.uint8, device=device)
                    parts = list(r.to(device).chunk(W)) if rank == 0 else None
                    dist.scatter(local, parts, src=0, group=pg)
                    r = local
                else:
                    r = r.to(device)
                replay_ids.append(r)
                for v in (
                    enc,
                    support.ids,
                    support.offsets,
                    support.replayed,
                    support.logprobs,
                    logs,
                    labels,
                    adv,
                    old,
                ):
                    digest.update(memoryview(v.view(torch.uint8).numpy()))
                ids = (r.to(device).long() + offset).flatten(1)
                opt.zero_grad(set_to_none=True)
                hidden = enc.to(device).repeat(1, 2048 // D) + expert(ids).to(torch.bfloat16).repeat(1, 32)
                hidden = network(hidden)
                s = support.to(device)
                target = labels.to(device)
                result = head(
                    hidden.unsqueeze(0), labels=target[None], temperature=torch.ones(1, L, device=device), support=s
                )
                lp = result["logprobs"].reshape(-1)
                # Clipped policy surrogate on replayed tokens plus a candidate calibration term.
                ratio = (lp - old.to(device)).exp()
                a = adv.to(device)
                policy = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
                weights = logs.to(device).exp()
                aux = (weights * (result["support_logprobs"] - s.logprobs).square()).mean()
                loss = policy[s.replayed].mean() + 0.001 * aux
                loss.backward()
                opt.step()
                losses.append(loss.detach())
                torch.cuda.synchronize()
            sync()
            train = now() - t0
            if rank == 0:
                store.set(f"trained{k}", b"1")
            store.get(f"released{k}")
            for r in replay_ids:
                digest.update(memoryview(r.cpu().numpy()))
            vals = collect(
                (train, stalled, sum(pool.bytes.values()) - before, digest.hexdigest(), torch.stack(losses).tolist())
            )
            check = [v[3] for v in vals]
            curve = np.array([v[4] for v in vals])
            assert np.isfinite(curve).all()
            if rep >= 0:
                if first is None:
                    first = (check, curve)
                assert first[0] == check, "rank replay contents mismatch"
                np.testing.assert_allclose(first[1], curve, atol=2e-5, rtol=1e-4)
            row = dict(
                rep=rep,
                mode=mode,
                train_s=max(x[0] for x in vals),
                stall_s=max(x[1] for x in vals),
                read_bytes=sum(x[2] for x in vals),
                digest=hashlib.sha256("".join(check).encode()).hexdigest(),
                mean_loss=float(curve.mean()),
                max_loss_diff=float(np.abs(first[1] - curve).max()) if rep >= 0 else None,
            )
            results.append(row)
            if rank == 0:
                save("replay", results)
                print("REPLAY trainer", row, flush=True)
            if OPT.get("broadcast") and k == len(list(cases())) - 1:
                from weights import export

                export(rank, network, expert, head)
                sync()
            del network, opt, head, expert
    if rank == 0:
        store.set("final", b"1")
    pool.drain()
    if OPT.get("compare_streams"):
        for pg in pools.values():
            dist.destroy_process_group(pg)
