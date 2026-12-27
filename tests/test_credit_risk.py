import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from credit_risk import (FEATURES, PROTECTED, evaluate, fairness_slices,
                         ks_statistic, make_synthetic, train_and_evaluate)

def test_synthetic_shape_and_no_leakage():
    df = make_synthetic(2000, seed=1)
    assert len(df) == 2000
    assert PROTECTED not in FEATURES and "default" not in FEATURES
    assert df["default"].mean() > 0.02  # both classes present

def test_ks_bounds():
    y = np.array([0, 0, 1, 1]); perfect = np.array([0.1, 0.2, 0.8, 0.9])
    assert ks_statistic(y, perfect) == 1.0
    assert 0.0 <= ks_statistic(y, np.array([0.5] * 4)) <= 1.0

def test_evaluate_keys():
    m = evaluate(np.array([0, 1, 0, 1]), np.array([0.2, 0.9, 0.4, 0.6]))
    for k in ["auc", "gini", "ks", "precision", "recall", "brier"]:
        assert k in m
    assert abs(m["gini"] - (2 * m["auc"] - 1)) < 1e-9

def test_models_beat_chance_and_fairness_reported():
    res = train_and_evaluate(seed=7)
    for name, r in res.items():
        assert r["metrics"]["auc"] > 0.70, name
        assert r["metrics"]["ks"] > 0.30, name
        assert set(r["fairness"]) >= {"A", "B", "approval_rate_ratio_B_over_A"}
        assert len(r["calibration"]) >= 5
