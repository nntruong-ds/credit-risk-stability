"""Kiểm tra quy tắc Pha A (src/crs/audit/rules.py) — phân loại cột ngày và thứ tự ưu tiên các quy tắc."""
import pandas as pd

from crs.audit.rules import date_base, date_class, decide, load_rules

RULES = load_rules()


def test_date_base_strips_prefixes():
    assert date_base("days_lastrejectdate_50D") == "lastrejectdate_50D"
    assert date_base("cba1_mindays_refreshdate_3813885D") == "refreshdate_3813885D"
    assert date_base("taxa1_maxdays_recorddate_4527225D") == "recorddate_4527225D"
    assert date_base("credamount_770A") is None


def test_date_classes():
    assert date_class("cba1_maxdays_dateofcredend_289D", RULES) == "A_planned"
    assert date_class("cba1_mindays_refreshdate_3813885D", RULES) == "B_metadata"
    assert date_class("days_lastapplicationdate_877D", RULES) == "C_past_event"


def _stats(**kw):
    base = {"feature": "x", "dtype": "DOUBLE", "date_class": None, "coverage_train": 0.9,
            "neg_share_train": None, "missing_w_early": 0.1, "missing_w_late": 0.1, "missing_drift": 0.0}
    return pd.DataFrame([{**base, **kw}])


def test_planned_dates_kept_even_if_all_negative():
    out = decide(_stats(feature="days_firstdatedue_489D", date_class="A_planned", neg_share_train=1.0), RULES, {})
    assert out["action_a"].iloc[0] == "keep"


def test_metadata_dates_dropped():
    out = decide(_stats(feature="cba1_mindays_lastupdate_1112D", date_class="B_metadata", neg_share_train=0.0), RULES, {})
    assert out["action_a"].iloc[0] == "drop" and out["reason_a"].iloc[0].startswith("R2")


def test_past_event_threshold():
    ok = decide(_stats(feature="days_x_1D", date_class="C_past_event", neg_share_train=0.005), RULES, {})
    bad = decide(_stats(feature="days_x_1D", date_class="C_past_event", neg_share_train=0.05), RULES, {})
    assert ok["action_a"].iloc[0] == "keep" and bad["action_a"].iloc[0] == "drop"


def test_coverage_drift_fraud_geo_placeholder():
    assert decide(_stats(coverage_train=0.01), RULES, {})["reason_a"].iloc[0].startswith("R4")
    assert decide(_stats(missing_drift=0.5), RULES, {})["reason_a"].iloc[0].startswith("R5")
    assert decide(_stats(feature="clientscnt_304L"), RULES, {})["action_a"].iloc[0] == "fraud_rule"
    geo = decide(_stats(feature="zip_1M", dtype="VARCHAR", mode_train="a"), RULES, {"zip_1M": list("abcdefghij") * 6})
    assert geo["action_a"].iloc[0] == "geo_candidate"
    ph = decide(_stats(feature="c_1M", dtype="VARCHAR", coverage_train=0.999, mode_train="a55475b1"), RULES, {})
    assert ph["placeholder_to_nan"].iloc[0]


def test_r3b_drops_companions_only_when_event_date_dropped():
    stats = pd.concat([
        _stats(feature="days_lastrejectdate_50D", date_class="C_past_event", neg_share_train=0.05),
        _stats(feature="lastrejectreason_759M", dtype="VARCHAR"),
        _stats(feature="days_lastapprdate_640D", date_class="C_past_event", neg_share_train=0.001),
        _stats(feature="lastapprcredamount_781A"),
    ], ignore_index=True)
    out = decide(stats, RULES, {}).set_index("feature")
    assert out.loc["lastrejectreason_759M", "action_a"] == "drop"
    assert out.loc["lastrejectreason_759M", "reason_a"].startswith("R3b")
    assert out.loc["lastapprcredamount_781A", "action_a"] == "keep"     # ngày của sự kiện không bị R3 loại
