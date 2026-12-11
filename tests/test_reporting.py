"""Kiểm tra phần trình bày thêm sau rà soát PHẦN S: TreeSHAP (crs.explain) và ví dụ VND (crs.business.illustrate)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from crs.business.illustrate import compare, vn
from crs.explain import contributions, group_share


def test_treeshap_rows_sum_to_model_log_odds():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=["a", "b", "c"])
    y = (X["a"] + rng.normal(size=500) > 0).astype(int)
    booster = lgb.train({"objective": "binary", "num_leaves": 4, "verbose": -1}, lgb.Dataset(X, y), 10)
    full = booster.predict(X, pred_contrib=True)
    c = contributions(booster, X)
    assert list(c.columns) == ["a", "b", "c"]
    np.testing.assert_allclose(c.sum(axis=1) + full[:, -1], booster.predict(X, raw_score=True), atol=1e-9)
    s = group_share(c.abs().mean(), {"a": "g1", "b": "g2", "c": "g2"})
    assert s.sum() == pytest.approx(1.0) and s.index[0] == "g1"


def test_business_comparison_same_policy_gives_zero_and_vn_format():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"WEEK_NUM": np.repeat(np.arange(10), 50), "ead": rng.uniform(1, 5, 500),
                       "target": (rng.random(500) < 0.1).astype(int)})
    pd_ = np.full(500, 0.1)
    ok = rng.random(500) < 0.9
    r = compare(df, ok, ok, pd_, pd_, margin=0.1, lgd=0.65, n_boot=50)
    assert r["diff"] == 0 and r["diff_lo"] == 0 and r["diff_hi"] == 0      # cùng chính sách → chênh 0
    e, y = df["ead"].to_numpy() * ok, df["target"].to_numpy()
    assert r["champ_profit"] == pytest.approx((0.1 * e * (1 - y) - 0.65 * e * y).sum() / e.sum())
    assert vn(1234567.891, ",.2f") == "1.234.567,89" and vn(-0.5, "+.1f") == "-0,5"
