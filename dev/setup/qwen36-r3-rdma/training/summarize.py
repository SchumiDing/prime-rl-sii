"""Reduce small benchmark receipts. Never include session addresses or control files."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from rails import selector


def read(path):
    return json.loads(path.read_text())


def priority_bytes(path):
    """Keep only per-priority byte deltas. Interface names are host-specific."""
    counters = defaultdict(int)
    for key, delta in read(path).items():
        match = re.search(r"-(?P<counter>(?:tx|rx)_prio[0-7]_bytes)$", key)
        if match:
            if delta < 0:
                raise ValueError("NIC counters reset during the measurement")
            counters[match["counter"]] += delta
    return dict(counters)


def summary(root, run):
    params = read(root / f"params-{run}.json")
    folder = root / f"batch-{run}"
    params.pop("hosts", None)
    report = dict(params=params)
    if params.get("rail_test"):
        report["traffic_by_node"] = [read(folder / f"traffic-{i}.json") for i in range(3)]
        for node in range(3):
            env = read(folder / f"qos-{node}.json")
            assert env["NCCL_IB_HCA"] == selector(params["training_hcas"])
            assert env["PRL_MOONCAKE_RDMA_DEVICES"] == params["devices"][node]
        if not params.get("replay"):
            probes = ["solo", "rdma"]
            if params.get("compare_streams"):
                probes.append("high-solo")
            for name in probes:
                report[f"{name}_probe"] = [read(folder / f"probe-{name}-{i}.json") for i in range(2)]
    if "training_fifo_tc" in params or "trace_tc" in params:
        for node in range(3):
            env = read(folder / f"qos-{node}.json")
            assert env["NCCL_IB_TC"] == (str(params["tc"]) if params.get("replay") else None)
            assert env["MC_IB_TC"] == str(params.get("trace_tc", 0))
            assert env["TORCH_NCCL_HIGH_PRIORITY"] == "0"
            if "training_fifo_tc" in params:
                assert env["NCCL_IB_FIFO_TC"] == str(params["training_fifo_tc"])
        report["qos_env_nodes_checked"] = 3
    if (folder / "transmitted.json").exists():
        report["source_port_tx_bytes"] = read(folder / "transmitted.json")
    ports = [root / f"ports-{run}.{i}.json" for i in range(3)]
    if all(p.exists() for p in ports):
        report["priority_bytes_by_node"] = [priority_bytes(p) for p in ports]
    tc_paths = [root / f"port-tc-{run}.{i}.json" for i in range(3)]
    if all(p.exists() for p in tc_paths):
        classes = [read(p) for p in tc_paths]
        assert all(value is None or type(value) is int for value in classes)
        report["global_port_tc_by_node"] = classes
    exits = [root / f"exit-{run}.{i}.json" for i in range(3)]
    if any(p.exists() for p in exits):
        receipts = [read(p) for p in exits]
        if any("worker_id" in r for r in receipts):
            # One random ID per long-lived launcher, independent of the hostname.
            report["workers"] = [r["worker_id"] for r in receipts]
        report["exits"] = [r["code"] for r in receipts]
        assert report["exits"] == [0, 0, 0]
    if params.get("master"):
        report["accounting"] = read(folder / "accounting.json")
        assert report["accounting"] == {"active": 0, "used": 0}

    rows = defaultdict(list)
    if params.get("replay"):
        digests = set()
        for source, train in zip(read(folder / "publisher.json"), read(folder / "replay.json"), strict=True):
            assert (source["rep"], source["mode"]) == (train["rep"], train["mode"])
            if train["rep"] < 0:
                continue
            digests.add(train.pop("digest"))
            assert source["steps"] == params["steps"]
            rows[source["mode"]].append({**source, **train})
        assert len(digests) == 1
        report["sha256"] = digests.pop()
        assert len(rows) == len(params.get("modes", range(6))) * (2 if params.get("compare_streams") else 1)
    else:
        for row in read(folder / "results.json"):
            if row["rep"] < 0:
                continue
            fixed = row["quota"] > 0
            if fixed:
                assert row["reads"] == 2 * params["ng"] * params["quota"]
            rows[("fixed/" if fixed else "continuous/") + row["mode"]].append(row)
        count = 4 if params.get("protocol") == "tcp" else 6
        extra = len(params.get("fixed_pacing_pct", [])) if count == 6 else 0
        if params.get("rail_test"):
            expected = {"continuous/solo", "continuous/tc", "fixed/tc"}
            if params.get("compare_streams"):
                expected.update({"continuous/high-solo", "continuous/both", "fixed/both"})
            assert set(rows) == expected
        else:
            assert len(rows) == count + (count - 1 + extra if params.get("fixed", True) else 0)
    if params.get("broadcast"):
        checksums = [read(folder / f"verified-{i}.json") for i in range(3)]
        assert checksums[0] == checksums[1] == checksums[2]
        report["weight_files"] = checksums[0]
        for row in read(folder / "broadcast.json"):
            if row["rep"] >= 0:
                rows[f"weights/{row['delay_ms']}ms/{row['mode']}"].append(row)
        assert sum(key.startswith("weights/") for key in rows) == 4

    report["groups"] = {}
    for key, values in rows.items():
        count = params.get("broadcast_repeats", 4) if key.startswith("weights/") else params["repeats"]
        values.sort(key=lambda v: v["rep"])
        assert [v["rep"] for v in values] == list(range(count))
        stats = {}
        for name in values[0]:
            if name in ("rep", "mode"):
                continue
            items = [v[name] for v in values]
            if all(v == items[0] for v in items) and name != "e2e_s":
                stats[name] = items[0]
            else:
                stats[name] = round(median(items), 7)
                if name in ("e2e_s", "step_ms", "max_loss_diff") or (
                    params.get("rail_test") and name in ("write_s", "stall_s", "train_s", "read_s")
                ):
                    stats[name + "_samples"] = [round(x, 7) for x in items]
        report["groups"][key] = stats
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=int, nargs="+")
    args = parser.parse_args()
    print(json.dumps({run: summary(args.root, run) for run in args.runs}, indent=2, allow_nan=False))
