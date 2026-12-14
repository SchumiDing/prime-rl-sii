"""Check the HCA selectors, port units and the shared vs isolated receipts on CPU."""

import json

import pytest
from rails import delta, rail_arms, selector, snapshot
from summarize import summary


def test_exact_port_selection():
    assert selector(["mlx5_0", "mlx5_1"]) == "=mlx5_0:1,mlx5_1:1"
    for bad in ([], "mlx5_0", ["mlx5_0,mlx5_1"], ["mlx5_0:1"], ["mlx5_0", "mlx5_0"]):
        with pytest.raises(ValueError):
            selector(bad)


def test_port_data_units_and_resets(tmp_path):
    base = tmp_path / "mlx5_7" / "ports" / "1" / "counters"
    base.mkdir(parents=True)
    for name in ("port_xmit_data", "port_rcv_data"):
        (base / name).write_text("100")
    first = snapshot(tmp_path)
    (base / "port_xmit_data").write_text("103")
    (base / "port_rcv_data").write_text("111")
    last = snapshot(tmp_path)
    assert delta(first, last) == {"mlx5_7": {"tx": 12, "rx": 44}}
    with pytest.raises(ValueError, match="reset"):
        delta(last, first)


def test_paired_load_order():
    assert rail_arms(286, False, 0) == [("solo", 0), ("tc", 0), ("tc", 286)]
    paired = [("solo", 0), ("high-solo", 0), ("tc", 0), ("both", 0), ("tc", 286), ("both", 286)]
    assert rail_arms(286, True, 0) == paired
    assert rail_arms(286, True, 1) == paired[::-1]


@pytest.mark.parametrize("compare", [False, True])
@pytest.mark.parametrize("count", [7, 8])
def test_rail_receipts(tmp_path, count, compare):
    devices = [f"mlx5_{i}" for i in range(count)]
    params = dict(rail_test=True, training_hcas=devices, devices=["mlx5_7"] * 3, ng=8, quota=286, repeats=1, trace_tc=0)
    params["compare_streams"] = compare
    (tmp_path / "params-1.json").write_text(json.dumps(params))
    folder = tmp_path / "batch-1"
    folder.mkdir()
    env = dict(
        NCCL_IB_HCA=selector(devices),
        PRL_MOONCAKE_RDMA_DEVICES="mlx5_7",
        NCCL_IB_TC=None,
        MC_IB_TC="0",
        TORCH_NCCL_HIGH_PRIORITY="0",
    )
    for i in range(3):
        (folder / f"qos-{i}.json").write_text(json.dumps(env))
        (folder / f"traffic-{i}.json").write_text("{}")
        if i < 2:
            for label in ("rdma", "solo", "high-solo"):
                (folder / f"probe-{label}-{i}.json").write_text("{}")
    rows = [dict(mode=m, quota=q, reads=q * 16, rep=0, e2e_s=1) for m, q in rail_arms(286, compare, 0)]
    (folder / "results.json").write_text(json.dumps(rows))
    assert summary(tmp_path, 1)["groups"]["fixed/tc"]["reads"] == 4576
    if compare:
        assert summary(tmp_path, 1)["groups"]["fixed/both"]["reads"] == 4576
        (folder / "results.json").write_text(json.dumps(rows[:-1]))
        with pytest.raises(AssertionError):
            summary(tmp_path, 1)
        (folder / "results.json").write_text(json.dumps(rows))
    env["NCCL_IB_HCA"] = "=mlx5_7:1"
    (folder / "qos-0.json").write_text(json.dumps(env))
    with pytest.raises(AssertionError):
        summary(tmp_path, 1)
