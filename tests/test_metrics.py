"""Kiểm tra các chỉ số dùng chung (src/crs/evaluate/metrics.py) — ví dụ tính tay được."""
import numpy as np
import pytest

from crs.evaluate.metrics import bootstrap_ci, gini, ks, psi, week_bootstrap_ci, week_paired_diff_ci


def test_ks_handles_tied_scores():
    assert ks([0, 1, 0, 1], [1, 1, 2, 2]) == 0          # hai nhóm cùng phân phối điểm (lỗi cũ: 0,5)
    assert ks([0, 0, 1, 1], [1, 2, 3, 4]) == 1          # tách hoàn toàn
    assert ks([0, 1, 1, 0], [1, 1, 2, 2]) == 0          # thứ tự trong nhóm trùng điểm không đổi kết quả


def test_psi_known_value_and_zero_for_same_distribution():
    assert psi([1, 1, 2, 2], [1, 1, 2, 2]) == 0
    # e = (0,5; 0,5), a = (0,25; 0,75): (0,25−0,5)·ln(0,5) + (0,75−0,5)·ln(1,5)
    assert psi([1, 1, 2, 2], [1, 2, 2, 2]) == pytest.approx(0.25 * np.log(2) + 0.25 * np.log(1.5))
    assert psi([1.0, np.nan], [1.0, np.nan]) == 0       # NaN là một nhóm riêng


def test_week_bootstrap_wider_than_case_bootstrap_when_weeks_differ():
    rng = np.random.default_rng(0)
    weeks = np.repeat(np.arange(15), 2000)
    shift = rng.normal(0, 1.0, 15)[weeks]                # mỗi tuần một mức "nhiễu chung"
    y = (rng.random(weeks.size) < 0.05).astype(int)
    p = y * 1.0 + rng.normal(0, 1.5, weeks.size) + shift * (y == 1)
    lo_c, hi_c = bootstrap_ci(y, p, n=200)
    lo_w, hi_w = week_bootstrap_ci(y, p, weeks, n=200)
    assert hi_w - lo_w > hi_c - lo_c
    d = week_paired_diff_ci(y, p, p, weeks, n=50)
    assert d["diff"] == 0 and not d["significant"]
    assert lo_w <= gini(y, p) <= hi_w
