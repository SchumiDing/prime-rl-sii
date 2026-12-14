"""Broadcast the last trained state to the two other hosts with bounded staging."""

import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import DIR, NODE, OPT, host_addr, save

from prime_rl.transports.r3p2p.artifacts import ArtifactPeer, inventory, schedule

BLOCK = 32 << 20
NAMES = ("trainer", "fast", "other")


def export(rank, network, expert, head):
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    params = {}
    for name, module in (("backbone", network), ("experts", expert)):
        with FSDP.summon_full_params(module, writeback=False, rank0_only=True):
            if rank == 0:
                params[name] = {k: v.detach().to("cpu", dtype=torch.bfloat16) for k, v in module.named_parameters()}
    if rank == 0:
        params["head"] = {k: v.detach().cpu() for k, v in head.named_parameters()}
        torch.save(params, Path(os.environ["EXPORT_ROOT"]) / "model.pt")


def config(delay, direct):
    settings = dict(
        source=NAMES[0],
        targets=list(NAMES[1:]),
        block_bytes=BLOCK,
        ranks={r: dict(capacity=BLOCK, protocol="rdma", preallocate_source=True) for r in NAMES},
        links=[
            dict(src=a, dst=b, mib_s=44000, latency_ms=0.1 + (delay if (a, b) == ("trainer", "other") else 0))
            for i, a in enumerate(NAMES)
            for b in NAMES[i + 1 :]
        ],
    )
    if direct:
        settings.update(
            payload_bytes=BLOCK,
            plan=dict(
                chunk_bytes=BLOCK,
                received_us={r: 0 for r in NAMES[1:]},
                transfers=[dict(start=0, end=1, part=0, src=NAMES[0], dst=r) for r in NAMES[1:]],
            ),
        )
    return settings


def exchange(root):
    receipts = []
    for delay in (0, OPT.get("delay_ms", 25)):
        control = DIR / f"weights-{delay}"
        control.mkdir(mode=0o700, exist_ok=True)
        rank = NAMES[NODE]
        peer = ArtifactPeer(config(delay, False), rank, host_addr(NODE), control)

        def delay_read(src, dst, size):
            if delay and (src, dst) == ("trainer", "other"):
                time.sleep(delay / 1000)

        peer.pool.before_read = delay_read
        try:
            for rep in range(-1, OPT.get("broadcast_repeats", 4)):
                for j, direct in enumerate((True, False) if rep % 2 == 0 else (False, True)):
                    peer.config = config(delay, direct)
                    # All three peers execute the same alternating plans over the same channels.
                    import hashlib
                    import json

                    peer.fingerprint = hashlib.sha256(json.dumps(peer.config, sort_keys=True).encode()).hexdigest()
                    if NODE and (root / "model.pt").exists():
                        (root / "model.pt").unlink()
                        root.rmdir()
                    start = time.perf_counter()
                    size = peer.transfer(f"step_{(rep + 1) * 2 + j}", root)
                    duration = time.perf_counter() - start
                    assert peer.peak <= BLOCK and peer.pool.used == 0
                    if NODE == 0:
                        edges = [(a, b) for _, _, _, a, b in next(schedule(peer.config, size))[-1]]
                        receipts.append(
                            dict(
                                rep=rep,
                                mode="direct" if direct else "planned",
                                delay_ms=delay,
                                size=size,
                                edges=edges,
                                e2e_s=duration,
                                peak=peer.peak,
                            )
                        )
                        save("broadcast", receipts)
        finally:
            peer.channels.close()
            peer.pool.drain()
    save(f"verified-{NODE}", inventory(root))


def run(launch):
    with TemporaryDirectory(prefix="fsdp-export-") as folder:
        os.environ["EXPORT_ROOT"] = folder
        launch()
        exchange(Path(folder) if NODE == 0 else Path(folder) / "incoming")
