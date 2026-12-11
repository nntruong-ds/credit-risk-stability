"""Kiểm tra Bước 7 (src/crs/models/benchmark.py) trên dữ liệu giả — biết trước đáp án."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from crs.config import ROOT
from crs.models import benchmark as b

SPEC = yaml.safe_load(b.SPEC_PATH.read_text(encoding="utf-8"))
GROUPS = yaml.safe_load(b.GROUPS_PATH.read_text(encoding="utf-8"))


def test_refit_rounds_scales_with_rows():
    assert b.refit_rounds(259, 244_224, 213_769) == 296


def test_select_challenger_first_within_margin_in_frozen_order():
    order = ["lgbm", "xgb", "catboost"]
    assert b.select_challenger({"lgbm": 0.640, "xgb": 0.652, "catboost": 0.600}, order, 0.01) == "xgb"
    assert b.select_challenger({"lgbm": 0.645, "xgb": 0.600, "catboost": 0.652}, order, 0.01) == "lgbm"


def test_to_catboost_removes_nan_and_keeps_numeric():
    X = pd.DataFrame({"c": pd.Categorical(["a", None, "b"]), "x": [1.0, np.nan, 3.0]})
    out = b.to_catboost(X, ["c"])
    assert out["c"].tolist() == ["a", b.NA_CAT, "b"] and out["x"].isna().sum() == 1


def test_no_class_weights_and_no_subsampling_in_params():
    p = b._lgb_params(SPEC)
    assert not {"is_unbalance", "scale_pos_weight", "bagging_fraction", "feature_fraction"} & set(p)
    assert p["deterministic"] and p["seed"] == 42


def test_windows_do_not_overlap_and_stay_in_train():
    (f0, f1), (e0, e1) = SPEC["windows"]["fit"], SPEC["windows"]["early_stop"]
    assert f1 < e0 and e1 <= 59 and SPEC["windows"]["refit"] == [0, 59]


def test_every_scorecard_variable_has_exactly_one_explicit_group():
    sc = json.loads(b.SC_SPEC_PATH.read_text(encoding="utf-8"))["features"]
    explicit = [v for g in GROUPS["groups"] for v in g.get("vars", [])]
    assert all(explicit.count(v) == 1 for v in sc)
    assert "khac" not in set(b.group_of(sc, GROUPS).values())


def test_group_rules_point_of_sale_fpd_is_not_client_delinquency():
    g = b.group_of(["posfpd10lastmonth_333P", "maxdpdlast12m_727P", "pers1_first_education_927M", "zzz_1L"], GROUPS)
    assert g == {"posfpd10lastmonth_333P": "khoan_vay", "maxdpdlast12m_727P": "tre_han",
                 "pers1_first_education_927M": "nhan_khau", "zzz_1L": "khac"}


def test_top_group_sums_positive_contributions_per_group():
    contrib = pd.DataFrame({"a": [0.5, -1.0], "b": [0.3, 0.2], "c": [0.4, -0.1]})
    top = b.top_group(contrib, {"a": "g1", "b": "g2", "c": "g2"})
    assert top.tolist() == ["g2", "g2"]                                     # 0,3+0,4 > 0,5 ; dòng 2 chỉ g2 dương


def test_calibration_slope_is_one_for_true_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.3, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    assert b.calibration_slope(y, p) == pytest.approx(1.0, abs=0.05)


def test_oot_acceptance_has_binding_sections():
    acc = yaml.safe_load(b.ACCEPT_PATH.read_text(encoding="utf-8"))
    assert {"discrimination", "calibration", "champion_challenger"} <= set(acc)
    assert acc["on_fail"]["tune_on_oot"] == "never"


def test_score_phase_refuses_when_frozen_file_changed(tmp_path, monkeypatch):
    fake = tmp_path / "x.yaml"
    fake.write_text("a: 1", encoding="utf-8")
    monkeypatch.setattr(b, "freeze_files", lambda: [fake])
    monkeypatch.setattr(b, "ROOT", tmp_path)
    monkeypatch.setattr(b, "REPORTS", tmp_path / "reports")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "benchmark_freeze.txt").write_text(f"sha256 x.yaml: {b.sha256(fake)}\n", encoding="utf-8")
    b.check_freeze()                                                        # khớp → không lỗi
    fake.write_text("a: 2", encoding="utf-8")
    with pytest.raises(SystemExit):
        b.check_freeze()
