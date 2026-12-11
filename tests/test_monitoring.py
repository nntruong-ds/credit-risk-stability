"""Kiểm tra Bước 10 (src/crs/monitoring) — dữ liệu giả, không cần dữ liệu thật."""
import numpy as np
import pandas as pd
import pytest
import yaml

from crs import oot
from crs.config import ROOT
from crs.monitoring import checks as C
from crs.monitoring import oot_x

SPEC = yaml.safe_load((ROOT / "configs" / "monitoring_spec.yaml").read_text(encoding="utf-8"))


def test_missing_rule_floor_and_boundary():
    ref = pd.DataFrame({"a": [0.10, 0.10, 0.10, 0.10], "b": [0.0, 0.2, 0.0, 0.2]})      # a: σ = 0 → sàn quyết định
    thr = C.missing_thresholds(ref, SPEC)
    assert thr.loc["a", "thr_warn"] == 0.05 and thr.loc["a", "thr_alert"] == 0.10
    assert thr.loc["b", "thr_alert"] == pytest.approx(6 * ref["b"].std())                 # b: 6σ > sàn
    cur = pd.DataFrame({"a": [0.15, 0.1501, 0.21], "b": [0.1, 0.1, 0.1]}, index=pd.Index([60, 61, 62], name="WEEK_NUM"))
    st = C.missing_status(cur, thr).set_index(["WEEK_NUM", "feature"])["status"]
    assert st[(60, "a")] == "xanh"          # lệch đúng bằng ngưỡng → chưa báo
    assert st[(61, "a")] == "vàng" and st[(62, "a")] == "đỏ"


def test_weekly_missing_counts_nan_per_week():
    d = pd.DataFrame({"WEEK_NUM": [1, 1, 2, 2], "x": [np.nan, 1.0, 2.0, 3.0],
                      "c": pd.Categorical(["u", None, None, None], categories=["u", "OTHER"])})
    w = C.weekly_missing(d, ["x", "c"])
    assert w.loc[1].tolist() == [0.5, 0.5] and w.loc[2].tolist() == [0.0, 1.0]


def test_psi_known_value_and_bands():
    s = C.weekly_psi(np.r_[np.zeros(50), np.ones(50)], np.r_[np.zeros(25), np.ones(75)], np.full(100, 80))
    assert s.loc[80] == pytest.approx(0.25 * np.log(2) + 0.25 * np.log(1.5), abs=1e-6)
    assert [C.psi_status(x, 0.10, 0.25) for x in (0.0999, 0.10, 0.25, 0.2501)] == ["xanh", "vàng", "vàng", "đỏ"]
    assert [C.band_status(x, 0.97, 0.02, 0.04) for x in (0.985, 0.9499, 0.92)] == ["xanh", "vàng", "đỏ"]


def test_decision_table_needs_two_months_and_oe_is_provisional():
    t = SPEC["decision"]["table"]
    assert C.recommend(["ổn", "thấp"], 1.0, SPEC) == t["gini_ok_oe_ok"]                 # 1 tháng thấp: chưa đủ
    assert C.recommend(["thấp", "thấp"], 1.0, SPEC) == t["gini_low_oe_ok"]
    assert C.recommend(["ổn", "không đủ"], 1.0, SPEC) == "không đủ dữ liệu"
    assert C.recommend(["ổn", "ổn"], 0.5, SPEC) == t["gini_ok_oe_ok"]                   # O/E tạm tính → bỏ qua
    firm = {**SPEC, "performance": {**SPEC["performance"], "maturity_months": 6}}
    assert C.recommend(["ổn", "ổn"], 1.5, firm) == t["gini_ok_oe_high"]
    assert C.recommend(["ổn", "ổn"], 0.5, firm) == t["gini_ok_oe_low"]
    assert C.recommend(["thấp", "thấp"], 1.5, firm) == t["gini_low_oe_off"]


def test_monthly_performance_flags_incomplete_months_and_min_bad():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-15", "2020-04-10", freq="h")                        # tháng 1 và 4 thiếu ngày
    y = (rng.random(len(dates)) < 0.05).astype(int)
    p = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.05, len(dates)), 0.001, 0.999)
    df = pd.DataFrame({"date_decision": dates, "target": y, "p": p, "pd": p, "phase": "valid"})
    assert C.complete_months(df["date_decision"]) == {"2020-02", "2020-03"}
    out = C.monthly_performance(df, {"m": ("p", "pd")}, {"m": 0.5}, SPEC, C.complete_months(df["date_decision"]))
    st = dict(zip(out["month"], out["gini_status"]))
    assert st["2020-01"] == st["2020-04"] == "tháng thiếu ngày" and st["2020-02"] == "ổn"
    few = C.monthly_performance(df.assign(target=0).assign(target=lambda x: (x.index % 1000 == 0).astype(int)),
                                {"m": ("p", "pd")}, {"m": 0.5}, SPEC, {"2020-02"})
    assert few.set_index("month").loc["2020-02", "gini_status"] == "không đủ"


def test_oot_x_refuses_before_step9_closed(tmp_path, monkeypatch):
    log = tmp_path / "oot_freeze.txt"
    monkeypatch.setattr(oot_x, "paths", lambda cfg: {"freeze": log})
    with pytest.raises(SystemExit):
        oot_x.weekly_missing_oot({}, ["a"])                       # chưa có file log
    log.write_text("=== KHOÁ\nS1 xong\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        oot_x.weekly_missing_oot({}, ["a"])                       # có S1 nhưng chưa ghép nhãn
    assert oot.paths  # module Bước 9 không bị đụng tới
