"""Compare 8 vs 7 training ports and normal vs high streams in one allocation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

METRICS = {
    "replay_s": ("raw2N", "high-raw2N", "e2e_s"),
    "solo_ms": ("continuous/solo", "continuous/high-solo", "step_ms"),
    "loaded_ms": ("continuous/tc", "continuous/both", "step_ms"),
    "fixed_s": ("fixed/tc", "fixed/both", "e2e_s"),
}


def compare(reports):
    launches = list(reports.values())
    workers = launches[0]["workers"]
    if len(workers) != 3 or len(set(workers)) != 3 or any(r["workers"] != workers for r in launches):
        raise ValueError("Expected the same three launchers in every run")
    data = defaultdict(list)
    configs = {}
    inputs = set()
    for report in launches:
        params = report["params"].copy()
        ports = params.pop("training_hcas")
        replay = params.get("replay", False)
        count = len(ports)
        if count not in (7, 8) or ports != [f"mlx5_{i}" for i in range(count)] or params["devices"] != ["mlx5_7"] * 3:
            raise ValueError("Expected shared or isolated mlx5_7")
        if params != configs.setdefault(replay, params) or report["exits"] != [0, 0, 0]:
            raise ValueError("Unmatched configuration or failed launcher")
        for metric, (normal, high, field) in METRICS.items():
            if replay != (metric == "replay_s"):
                continue
            pair = []
            for key in (normal, high):
                group = report["groups"][key]
                if replay:
                    inputs.add((report["sha256"], group["read_bytes"]))
                samples = group.get(field + "_samples", [group[field]] * params["repeats"])
                if len(samples) != params["repeats"] or min(samples) <= 0:
                    raise ValueError("Incomplete measurements")
                pair.append(samples)
            data[metric, count].append(pair)
    if len(inputs) != 1:
        raise ValueError("Replay contents or read volume changed")

    output = {}
    for metric in METRICS:
        for count in (8, 7):
            runs = data[metric, count]
            if len(runs) != 2:
                raise ValueError("Expected two launches per layout and workload")
            normal, high = ([x for run in runs for x in run[i]] for i in (0, 1))
            output[f"{metric}/{count}"] = {
                "normal": median(normal),
                "high": median(high),
                "pairs": len(normal),
                "high_faster": sum(b < a for a, b in zip(normal, high, strict=True)),
                "paired_median_reduction_pct": median(100 * (1 - b / a) for a, b in zip(normal, high, strict=True)),
                "launch_medians": [[median(a), median(b)] for a, b in runs],
            }
            if metric == "replay_s" and all(len(a) > 1 for a, _ in runs):
                # The first timed 2N trial always uses the normal stream after 4N warmup.
                output[f"{metric}/{count}"]["without_first_pair"] = {
                    name: median(value for run in runs for value in run[i][1:])
                    for i, name in enumerate(("normal", "high"))
                }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.receipts.read_text())), indent=2, allow_nan=False))
