"""Kiểm tra khung đánh giá (src/crs/evaluate/metrics.py) trên số liệu biết trước đáp án."""
import numpy as np
import pandas as pd
import pytest

from crs.evaluate import metrics as m

rng = np.random.default_rng(0)
Y = rng.integers(0, 2, 2000)


def test_gini_perfect_random_and_inverted():
    assert m.gini(Y, Y) == pytest.approx(1.0)
    assert m.gini(Y, 1 - Y) == pytest.approx(-1.0)
    assert abs(m.gini(Y, rng.random(len(Y)))) < 0.1
    assert np.isnan(m.gini(np.zeros(10), np.arange(10)))       # một lớp → không tính được


def test_oe_and_brier():
    y = np.array([0, 0, 0, 1])
    assert m.oe(y, np.full(4, 0.25)) == pytest.approx(1.0)       # dự báo đúng mức
    assert m.oe(y, np.full(4, 0.50)) == pytest.approx(0.5)       # dự báo gấp đôi → O/E 0,5
    assert m.brier(y, y) == 0.0


def test_ks_perfect_separation():
    assert m.ks(Y, Y) == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate():
    p = Y + rng.normal(0, 1, len(Y))
    lo, hi = m.bootstrap_ci(Y, p, n=100)
    assert lo < m.gini(Y, p) < hi


def test_paired_diff_identical_models_is_zero():
    p = rng.random(len(Y))
    d = m.paired_diff_ci(Y, p, p, n=50)
    assert d["diff"] == 0 and not d["significant"]


def test_gini_stability_penalises_downward_slope():
    flat = pd.DataFrame({"WEEK_NUM": range(10), "gini": [0.6] * 10})
    down = pd.DataFrame({"WEEK_NUM": range(10), "gini": [0.6 - 0.01 * w for w in range(10)]})
    assert m.gini_stability(flat) == pytest.approx(0.6)
    assert m.gini_stability(down) < m.gini_stability(flat) - 0.5   # 88 × độ dốc −0,01 = −0,88
