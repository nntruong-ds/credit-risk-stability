"""Kiểm tra Bước 8 (calibrate.py, business/cutoff.py) trên dữ liệu giả — biết trước đáp án."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from crs.business import cutoff as c
from crs.evaluate.metrics import gini
from crs.models import calibrate as cal
from crs.models.benchmark import calibration_slope

RNG = np.random.default_rng(0)
P = RNG.beta(1, 25, 50_000)                                    # PD thô kiểu credit: lệch phải, TB ~3,8%
Y = (RNG.random(P.size) < P).astype(int)
RULE = {"intercept_only_if_abs_dev_le": 0.10, "platt_band": [0.8, 1.2]}


def test_intercept_shift_hits_target_and_keeps_gini():
    a = cal.solve_intercept(P, 0.0333)
    q = cal.apply_calibration(P, a, 1.0)
    assert q.mean() == pytest.approx(0.0333, abs=1e-9)
    assert gini(Y, q) == pytest.approx(gini(Y, P), abs=1e-12)               # thứ hạng không đổi


def test_logit_of_mean_shortcut_misses_target():
    a_short = c.logit(0.0333) - c.logit(P.mean())
    assert abs(cal.apply_calibration(P, a_short, 1.0).mean() - 0.0333) > 1e-4   # Jensen: lối tắt sai


def test_platt_recovers_known_slope_and_intercept():
    p = RNG.uniform(0.005, 0.3, 200_000)
    true = cal.sigmoid(0.3 + 0.8 * c.logit(p))
    y = (RNG.random(p.size) < true).astype(int)
    assert calibration_slope(y, p) == pytest.approx(0.8, abs=0.05)


def test_choose_method_branches():
    assert [cal.choose_method(b, RULE) for b in (0.95, 1.08, 0.85, 1.15, 0.7, 1.25)] == \
        ["intercept", "intercept", "platt", "platt", "stop", "stop"]


def test_assign_grade_edges_go_up_and_always_eight_grades():
    edges = [0.005, 0.009, 0.015, 0.025, 0.04, 0.07, 0.12]
    assert cal.assign_grade([0.001, 0.005, 0.0499, 0.12, 0.9], edges).tolist() == [1, 2, 6, 8, 8]
    assert set(cal.assign_grade(np.linspace(0, 0.5, 1000), edges)) == set(range(1, 9))


def test_merge_small_grades_removes_edge_next_to_tiny_grade():
    pd_ = np.r_[np.full(10, 0.001), np.full(500, 0.02), np.full(490, 0.2)]   # hạng 1 chỉ 1%
    edges, log = cal.merge_small_grades([0.005, 0.05], pd_, 0.03)
    assert edges == [0.05] and "hạng 1" in log[0]


def test_jeffreys_matches_beta_and_contains_rate():
    lo, hi = cal.jeffreys(5, 1800)
    assert lo == pytest.approx(beta.ppf(0.025, 5.5, 1795.5)) and lo < 5 / 1800 < hi


def test_breakeven_and_score_round_trip():
    assert c.breakeven_pd(0.10, 0.65) == pytest.approx(0.1333, abs=1e-4)
    factor, offset = 20 / np.log(2), 600 - 20 / np.log(2) * np.log(50)
    assert c.pd_to_score(1 / 51, offset, factor) == pytest.approx(600)          # odds 50:1 ↔ 600 điểm
    assert c.score_to_pd(c.pd_to_score(0.07, offset, factor), offset, factor) == pytest.approx(0.07)


def test_profit_curve_marginal_bad_rate_and_cumulative_profit():
    y, p, e = np.array([0, 0, 1, 0, 1]), np.array([0.01, 0.02, 0.3, 0.05, 0.5]), np.ones(5)
    t = c.profit_curve(y, p, e, margin=0.1, lgd=0.5, step=0.2)
    assert t["bad_rate_marginal"].tolist() == [0, 0, 0, 1, 1]                   # thứ tự PD: .01 .02 .05 .3 .5
    assert t["profit_realised"].iloc[-1] == pytest.approx(3 * 0.1 - 2 * 0.5)


def test_optimal_cut_is_at_breakeven_when_pd_is_true():
    t = c.profit_curve(Y, P, np.ones(P.size), 0.10, 0.65, 0.01)
    best = t.loc[t["profit_expected"].idxmax(), "cut_pd"]
    assert best == pytest.approx(c.breakeven_pd(0.10, 0.65), abs=0.01)       # tối ưu ở PD BIÊN = PD hoà vốn


def test_calibrate_refuses_when_frozen_file_changed(tmp_path, monkeypatch):
    f = tmp_path / "spec.yaml"
    f.write_text("a: 1", encoding="utf-8")
    monkeypatch.setattr(cal, "ROOT", tmp_path)
    monkeypatch.setattr(cal, "FREEZE", tmp_path / "freeze.txt")
    (tmp_path / "freeze.txt").write_text(f"sha256 spec.yaml: {cal.sha256(f)}\n", encoding="utf-8")
    cal.check([f])
    f.write_text("a: 2", encoding="utf-8")
    with pytest.raises(SystemExit):
        cal.check([f])


def test_freeze_rerun_keeps_original_time(tmp_path, monkeypatch):
    f = tmp_path / "spec.yaml"
    f.write_text("a: 1", encoding="utf-8")
    monkeypatch.setattr(cal, "ROOT", tmp_path)
    monkeypatch.setattr(cal, "FREEZE", tmp_path / "freeze.txt")
    monkeypatch.setattr(cal, "frozen_files", lambda: [f])
    first = cal.freeze().splitlines()[0]
    text = cal.freeze()
    assert text.splitlines()[0] == first and "Chạy lại lúc" in text
