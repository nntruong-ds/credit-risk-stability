"""Kiểm tra scorecard (src/crs/models/scorecard.py) trên dữ liệu giả 5.000 hồ sơ — biết trước đáp án."""
import warnings

import numpy as np
import pandas as pd
import pytest

from crs.models import scorecard as s

warnings.filterwarnings("ignore", category=UserWarning)
SC = {"min_bin_size": 0.05, "max_n_prebins": 20, "monotonic_trend": "auto_asc_desc", "metric_missing": "empirical",
      "n_jobs": 1, "pdo": 20, "base_odds": 50, "base_score": 600}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 5000
    x1 = rng.normal(size=n)
    x1[rng.random(n) < 0.2] = np.nan                       # 20% thiếu dữ liệu
    x2 = rng.normal(size=n)
    cat = pd.Categorical(rng.choice(["a", "b", "c", None], n))
    lin = -3 + 1.2 * np.nan_to_num(x1) + 0.6 * x2 + 0.8 * (np.asarray(cat) == "a")
    y = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(int)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x2_copy": x2 + rng.normal(0, 0.05, n), "noise": rng.normal(size=n), "cat": cat})
    return X, y


@pytest.fixture(scope="module")
def card(data):
    X, y = data
    c, dropped = s.fit_scorecard(X, y, ["x1", "x2", "cat"], ["cat"], SC)
    return c


def test_candidate_features_excludes_gender_and_non_keep():
    audit = pd.DataFrame({"feature": ["a_1A", "pers1_first_sex_738L", "b_2M", "zip_3M"],
                          "action": ["keep", "keep", "keep", "geo_drop"], "dtype": ["DOUBLE", "VARCHAR", "VARCHAR", "VARCHAR"],
                          "placeholder_to_nan": [False, False, True, False]})
    feats, cats, ph = s.candidate_features(audit)
    assert feats == ["a_1A", "b_2M"] and cats == ["b_2M"] and ph == ["b_2M"]


def test_corr_filter_keeps_higher_iv_of_a_near_duplicate_pair(data):
    X, y = data
    bp = s.make_binning(["x2", "x2_copy", "noise"], [], SC).fit(X[["x2", "x2_copy", "noise"]], y)
    woe = bp.transform(X[["x2", "x2_copy", "noise"]], metric="woe")
    kept, dropped = s.corr_filter(woe, ["x2", "x2_copy", "noise"], 0.7)
    assert kept == ["x2", "noise"] and "x2" in dropped["x2_copy"]


def test_categorical_with_nan_and_monotonic_numeric_bins(data):
    X, y = data
    bp = s.make_binning(["x1", "cat"], ["cat"], SC).fit(X[["x1", "cat"]], y)
    assert not bp.transform(X[["x1", "cat"]], metric="woe", metric_missing="empirical").isna().any().any()
    t = bp.get_binned_variable("x1").binning_table.build()
    rate = t.loc[~t["Bin"].astype(str).isin(["Special", "Missing", ""]), "Event rate"].iloc[:-1].astype(float)
    assert rate.is_monotonic_increasing or rate.is_monotonic_decreasing


def test_points_sum_to_score_and_all_coefficients_negative(card, data):
    X, _ = data
    feats = ["x1", "x2", "cat"]
    assert np.allclose(card.transform(X[feats]).sum(axis=1), card.score(X[feats]))
    assert (card.estimator_.coef_ < 0).all()                       # WoE = ln(%tốt/%xấu) → hệ số âm
    assert pd.Series(card.score(X[feats])).corr(pd.Series(card.predict_proba(X[feats])[:, 1]), method="spearman") < 0


def test_scaling_600_points_at_odds_50_and_pdo_20(data):
    X, y = data
    c = s.build_scorecard(["x1", "x2"], [], {**SC})
    c.rounding = False
    c.fit(X[["x1", "x2"]], y, metric_missing="empirical")
    p = c.predict_proba(X[["x1", "x2"]])[:, 1]
    ln_odds = np.log((1 - p) / p)
    slope, intercept = np.polyfit(ln_odds, c.score(X[["x1", "x2"]]), 1)
    assert slope == pytest.approx(20 / np.log(2), rel=1e-6)
    assert intercept + slope * np.log(50) == pytest.approx(600, abs=1e-6)


def test_reason_codes_follow_points_lost(card, data):
    X, _ = data
    feats = ["x1", "x2", "cat"]
    sample = X[feats].head(300)
    ref = s.reason_reference(card, X[feats], "mean")
    rc = s.reason_codes(card, sample, ref, k=3, min_loss=5)
    loss = ref[feats] - card.transform(sample)
    for i, row in rc.iterrows():
        codes = [c for c in row if c]
        names = [c.replace("Không có thông tin về ", "") for c in codes]
        assert len(set(names)) == len(names)                                     # không trùng lý do
        assert all(loss.loc[i, n] >= 5 for n in names)                          # chỉ biến mất ≥ 5 điểm
        assert names == sorted(names, key=lambda n: -loss.loc[i, n])            # xếp theo điểm mất giảm dần
    assert s.reason_codes(card, sample, ref, min_loss=10_000).isna().all().all()  # không ai mất 10.000 điểm


def test_reference_max_is_best_bin_and_mean_is_population_average(card, data):
    X, _ = data
    feats = ["x1", "x2", "cat"]
    pts = card.transform(X[feats])
    assert (s.reason_reference(card, X[feats], "max")[feats] >= pts.max()[feats]).all()
    assert np.allclose(s.reason_reference(card, X[feats], "mean"), pts.mean())


def test_missing_value_gives_missing_info_code(card, data):
    X, _ = data
    row = X.loc[[X.index[X["x1"].isna()][0]], ["x1", "x2", "cat"]]
    ref = s.reason_reference(card, X[["x1", "x2", "cat"]], "max")
    rc = s.reason_codes(card, row, ref, k=3, min_loss=0)                       # mốc max + min_loss=0 → cả 3 biến
    assert "Không có thông tin về x1" in rc.iloc[0].tolist()


def test_choose_k_smallest_within_tolerance():
    curve = pd.DataFrame({"k": [1, 2, 3, 4], "gini_check": [0.40, 0.548, 0.551, 0.552]})
    assert s.choose_k(curve, 0.005) == 2


def test_vif_detects_collinearity(data):
    X, _ = data
    v = s.vif(X[["x2", "x2_copy", "noise"]])
    assert v["x2"] > 5 and v["noise"] < 1.1


def test_bin_stability_flags_codebook_change():
    rng = np.random.default_rng(1)
    n = 4000
    a = np.r_[np.ones(n // 2, bool), np.zeros(n // 2, bool)]
    old = rng.choice(["P204", "X"], n // 2, p=[0.5, 0.5])
    new = rng.choice(["b619", "X"], n // 2, p=[0.5, 0.5])                     # cùng tổ chức, đổi mã
    bins = pd.DataFrame({"inst": np.r_[old, new]})
    y = rng.integers(0, 2, n)
    st = s.bin_stability(bins, y, a, ~a, min_bad=30)
    assert st.loc[0, "psi"] > 1
