"""Tests for small counter and QoS receipts without importing GPU dependencies."""

import json

import pytest
from counters import traffic_class
from summarize import priority_bytes, summary


def test_filter_and_aggregate_port_deltas(tmp_path):
    path = tmp_path / "counts.json"
    path.write_text(
        json.dumps(
            {
                "nic-a-rx_prio5_bytes": 7,
                "nic-b-rx_prio5_bytes": 4,
                "nic-a-tx_prio0_bytes": 6,
                "nic-b-rx_prio15_bytes": 2,
                "nic-a-tx_prio0_dropped_bytes": 11,
            }
        )
    )
    assert priority_bytes(path) == {"rx_prio5_bytes": 11, "tx_prio0_bytes": 6}
    path.write_text(json.dumps({"nic-a-rx_prio5_bytes": -2}))
    with pytest.raises(ValueError, match="reset"):
        priority_bytes(path)


def test_reject_mismatched_control_tc(tmp_path):
    (tmp_path / "params-1.json").write_text(json.dumps({"training_fifo_tc": 186}))
    folder = tmp_path / "batch-1"
    folder.mkdir()
    for node in range(3):
        env = dict(
            NCCL_IB_TC=None, MC_IB_TC="0", TORCH_NCCL_HIGH_PRIORITY="0", NCCL_IB_FIFO_TC="0" if node == 2 else "186"
        )
        (folder / f"qos-{node}.json").write_text(json.dumps(env))
    with pytest.raises(AssertionError):
        summary(tmp_path, 1)


def test_only_report_global_traffic_class(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_COUNTER_HCA", "example")
    path = tmp_path / "example" / "tc" / "1" / "traffic_class"
    assert traffic_class(tmp_path) is None
    path.parent.mkdir(parents=True)
    for text, expected in (
        ("Global tclass=186\n", 186),
        ("-1", -1),
        ("tclass=0", 0),
        ("tclass=16,src_ip=192.0.2.1", None),
    ):
        path.write_text(text)
        assert traffic_class(tmp_path) == expected
