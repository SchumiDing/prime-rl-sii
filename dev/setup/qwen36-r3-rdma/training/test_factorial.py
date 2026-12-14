"""Validate the within-allocation comparisons using tiny synthetic receipts."""

import pytest
from factorial import compare


def fixture():
    reports = {}
    for i, count in enumerate((8, 7, 7, 8, 7, 8, 8, 7)):
        replay = i < 4
        params = dict(
            training_hcas=[f"mlx5_{h}" for h in range(count)],
            devices=["mlx5_7"] * 3,
            replay=replay,
            repeats=2,
        )
        groups = {}
        if replay:
            groups["raw2N"] = dict(e2e_s=2, e2e_s_samples=[1, 3], read_bytes=10)
            groups["high-raw2N"] = dict(e2e_s=2, e2e_s_samples=[2, 2], read_bytes=10)
        else:
            for mode in ("solo", "high-solo", "tc", "both"):
                groups[f"continuous/{mode}"] = dict(step_ms=31)
            for mode in ("tc", "both"):
                groups[f"fixed/{mode}"] = dict(e2e_s=1, e2e_s_samples=[1, 1])
        reports[i] = dict(workers=["a", "b", "c"], exits=[0, 0, 0], sha256="same", params=params, groups=groups)
    return reports


def test_pairs_and_medians():
    reports = fixture()
    reports[0]["groups"]["raw2N"].update(e2e_s=51, e2e_s_samples=[2, 100])
    result = compare(reports)
    assert result["replay_s/8"]["normal"] == 2.5
    assert result["replay_s/8"]["high_faster"] == 2
    assert result["loaded_ms/7"]["pairs"] == 4
    assert result["replay_s/8"]["without_first_pair"] == {"normal": 51.5, "high": 2}
    assert "without_first_pair" not in result["loaded_ms/7"]


def test_mixed_launchers_or_inputs():
    reports = fixture()
    reports[2]["workers"][0] = "replacement"
    with pytest.raises(ValueError, match="launchers"):
        compare(reports)
    reports = fixture()
    reports[1]["sha256"] = "different"
    with pytest.raises(ValueError, match="contents"):
        compare(reports)
    reports = fixture()
    reports[7]["params"]["quota"] = 100
    with pytest.raises(ValueError, match="Unmatched"):
        compare(reports)
