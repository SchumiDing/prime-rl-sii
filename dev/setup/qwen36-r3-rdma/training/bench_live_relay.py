"""Fault injection for the native Mooncake weight relay, with two or three CPU hosts."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from prime_rl.transports.r3p2p.weight_relay import WeightRelay, localize_plan


def wait(path):
    end = time.monotonic() + 150
    while not path.exists():
        if (root / "failed").exists() or time.monotonic() > end:
            raise RuntimeError(f"peer unavailable while waiting for {path}")
        time.sleep(0.05)


class FaultPeer(WeightRelay):
    def serve_chunk(self, conn, identity, index):
        if role == "relay" and index == 3:
            (root / "relay-fault").touch()
            os._exit(42)
        return super().serve_chunk(conn, identity, index)

    def obtain(self, identity, index, size, digest):
        if role == "partial" and index == 5:
            (root / "partial-fault").touch()
            os._exit(43)
        return super().obtain(identity, index, size, digest)


def plan(which):
    return dict(load=None, deltas=[str(root / "broadcasts" / f"step_{which}")], index_map=None)


def run():
    if role == "controller":
        # Independent receiving process exits after five durable chunks.
        cmd = [sys.executable, __file__, str(root)]
        assert subprocess.call(cmd + ["partial"]) == 43
        assert (root / "partial-fault").exists()
        subprocess.run(cmd + ["target"], check=True)
        return
    site = "target" if role == "partial" else role
    os.environ.update(PRL_WEIGHT_RELAY_CONFIG=str(root / "config.json"), PRL_WEIGHT_RELAY_SITE=site)
    wait(root / "config.json")
    cfg = json.loads((root / "config.json").read_text())
    ip = cfg["ranks"][site]["ip"]
    node = FaultPeer(cfg, site, ip)
    with node.server() as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        if site == "source":
            import torch
            from bench_rollout_failover import anchor, delta, digest

            from prime_rl.transports.r3p2p import rollout_patch as rp

            base = torch.zeros((1024, 1024), dtype=torch.bfloat16)
            generator = torch.Generator().manual_seed(345)
            local = node.local / "weights"
            local.mkdir()
            for step in range(4):
                path = root / "broadcasts" / f"step_{step}"
                current = torch.randn(base.shape, generator=generator, dtype=base.dtype) if step else base
                delta(path, step, base, current)
                if step == 1:
                    anchor(path, current)
                    ckpt = root / "checkpoints" / "step_1"
                    (ckpt / "trainer").mkdir(parents=True)
                    # Only the trainer test exercises DCP. This fixture supplies the commit marker.
                    (ckpt / "trainer/.metadata").touch()
                    rp.advance(local, path, ckpt)
                else:
                    rp.advance(local, path)
                if step == 3:
                    assert not (path / ".want-patch").exists()
                (root / f"sha-{step}").write_text(digest(current))
                base = current
            (root / "source-ready").touch()
            wait(root / "verified")
            return
        wait(root / "source-ready")
        if role == "relay":
            localize_plan(plan(2))
            (root / "relay-ready").touch()
            wait(root / "verified")
            raise RuntimeError("Relay was never used")
        wait(root / "relay-ready")
        if role == "partial":
            localize_plan(plan(3))
            raise RuntimeError("Receiver was never interrupted")
        second = localize_plan(plan(2))
        assert (root / "relay-fault").is_file()
        first = dict(node.metrics)
        assert first["relay"] == 3 * node.chunk and first["failed_reads"] == 1
        third = localize_plan(plan(3))
        count = dict(node.metrics)
        assert count["reused_bytes"] == 5 * node.chunk

        def size(p):
            return sum(f.stat().st_size for f in (Path(p["deltas"][0]) / "delta").iterdir())

        assert first["relay"] + first["source"] == size(second)
        assert count["source"] - first["source"] + count["reused_bytes"] == size(third)
        import torch
        from bench_rollout_failover import apply, digest, sw

        from prime_rl.transports.r3p2p.rollout_patch import recovery_plan

        base, patch = recovery_plan(root / "broadcasts" / "step_3")
        assert not Path(patch).exists()
        anchor_plan = localize_plan(dict(load=base, deltas=[patch], index_map=None))
        entry = sw.checkpoint_index(Path(anchor_plan["load"]))["proj.weight"]
        a = torch.empty(entry[0], dtype=entry[1])
        sw.read_checkpoint_range(entry, 0, a.numel(), a.view(torch.uint8).reshape(-1).numpy())
        b = apply(Path(second["deltas"][0]), a)
        c = apply(Path(third["deltas"][0]), b)
        fast = apply(Path(anchor_plan["deltas"][0]), a)
        for i, w in enumerate((a, b, c), 1):
            assert digest(w) == (root / f"sha-{i}").read_text()
        assert digest(c) == digest(fast)
        result = dict(
            protocol=dict(node.pool.protocol_bytes),
            chunk_bytes=node.chunk,
            relay_bytes=first["relay"],
            fallback_bytes=first["source"],
            version2_bytes=size(second),
            resumed_bytes=count["reused_bytes"],
            version3_bytes=size(third),
            new_bytes=count["source"] - first["source"],
            replanned=first["failed_reads"],
            matching_delta_and_patch=digest(c),
        )
        (root / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
        (root / "verified").touch()


if __name__ == "__main__":
    root, role = Path(sys.argv[1]), sys.argv[2]
    try:
        run()
    except BaseException:
        (root / "failed").touch()
        raise
