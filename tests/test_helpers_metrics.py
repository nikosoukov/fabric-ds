import numpy as np

from ds_helpers.metrics import auc_by_group, calibration_gap, evaluate_binary, ks_statistic


def test_ks_statistic_perfect_and_random_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == 1.0
    rng = np.random.default_rng(0)
    assert ks_statistic(rng.integers(0, 2, 5000), rng.random(5000)) < 0.1


def test_evaluate_binary_returns_expected_keys():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + 0.35 * rng.random(2000), 0, 1)
    metrics = evaluate_binary(y, p)
    assert set(metrics) == {"auc", "pr_auc", "log_loss", "ks", "n", "base_rate", "calibration_gap"}
    assert metrics["auc"] > 0.6 and metrics["n"] == 2000


def test_calibration_gap_zero_for_perfectly_calibrated():
    y = np.array([1, 0, 0, 0])
    assert calibration_gap(y, np.full(4, 0.25)) == 0.0
    assert abs(calibration_gap(y, np.full(4, 0.35)) - 0.10) < 1e-12


def test_auc_by_group_skips_small_and_single_class_groups():
    rng = np.random.default_rng(3)
    y = np.concatenate([rng.integers(0, 2, 3000), rng.integers(0, 2, 100), np.zeros(3000, dtype=int)])
    p = rng.random(len(y))
    groups = np.array(["big"] * 3000 + ["small"] * 100 + ["one_class"] * 3000)
    out = auc_by_group(y, p, groups, min_n=2000)
    assert list(out) == ["big"]
    assert 0.4 < out["big"] < 0.6
