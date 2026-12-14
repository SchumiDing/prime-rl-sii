"""Optional local Mellanox port counters around one three-host benchmark case."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def traffic_class(root=Path("/sys/class/infiniband")):
    """Read the global port override only. Never export per-address rules."""
    hca = os.getenv("BENCH_COUNTER_HCA", "mlx5_0")
    path = root / hca / "tc/1/traffic_class"
    try:
        with path.open() as stream:
            value = stream.read(4096)
    except OSError:
        return None
    match = re.fullmatch(r"(?:Global tclass=|tclass=)?(-?\d+)", value.strip())
    return int(match[1]) if match else None


def stats():
    hca = os.getenv("BENCH_COUNTER_HCA", "mlx5_0")
    result = {}
    for dev in (Path("/sys/class/infiniband") / hca / "device/net").glob("*"):
        try:
            proc = subprocess.run(["./port-priority", dev.name], capture_output=True, timeout=3, text=True)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"Port counters unavailable on {dev.name}: {error}", file=sys.stderr)
            continue
        if proc.returncode:
            print(f"Port counters unavailable on {dev.name} (exit {proc.returncode})", file=sys.stderr)
            continue
        for line in proc.stdout.splitlines():
            key, value = line.split()
            result[f"{dev.name}-{key}"] = int(value)
    return result


if __name__ == "__main__":
    node, run = map(int, sys.argv[1:])
    Path(f"port-tc-{run}.{node}.json").write_text(json.dumps(traffic_class()))
    start = stats()
    rc = subprocess.run([sys.executable, "bench.py", str(node), str(run)]).returncode
    delta = {key: end - start[key] for key, end in stats().items() if key in start and end != start[key]}
    Path(f"ports-{run}.{node}.json").write_text(json.dumps(delta))
    sys.exit(rc)
