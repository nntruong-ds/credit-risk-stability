"""Kiểm tra các hàm Pha B (src/crs/audit/leakage.py) không cần dữ liệu thật."""
import pandas as pd
import pytest

from crs.audit.leakage import apply_placeholder, frequency_encode, manual_review


def test_manual_review_drops_calendar_columns_only():
    feats = ["cba1_max_dpdmaxdateyear_596T", "cba1_mean_overdueamountmaxdatemonth_365T",
             "annuitynextmonth_57A", "has_cb"]
    drop, watch = manual_review(feats)
    assert set(drop) == {"cba1_max_dpdmaxdateyear_596T", "cba1_mean_overdueamountmaxdatemonth_365T"}
    assert all(drop.values()) and "has_cb" in watch          # mỗi cột loại đều có lý do


def test_frequency_encode_learns_on_fit_only():
    fit = pd.Series(["a", "a", "b", "c"])
    _, new = frequency_encode(fit, fit, pd.Series(["a", "z"]))
    assert new.tolist() == [0.5, 0.0]                         # giá trị chưa thấy → 0


def test_placeholder_becomes_nan():
    df = pd.DataFrame({"x": pd.Categorical(["a55475b1", "k", None])})
    out = apply_placeholder(df, ["x"])
    assert out["x"].isna().sum() == 2 and "a55475b1" not in out["x"].cat.categories


def test_policy_review_drops_gender_only():
    from crs.audit.leakage import policy_review
    feats = ["pers1_first_sex_738L", "pers1_ndist_gender_992L", "pers1_first_maritalst_703L", "age_years"]
    assert set(policy_review(feats)) == {"pers1_first_sex_738L", "pers1_ndist_gender_992L"}


def test_phase_b_refuses_when_phase_a_changed(tmp_path):
    from crs.audit.leakage import check_phase_a
    from crs.audit.rules import sha256
    rules_file, csv = tmp_path / "rules.yaml", tmp_path / "audit_phase_a.csv"
    rules_file.write_text("a: 1", encoding="utf-8")
    csv.write_text("feature\nx\n", encoding="utf-8")
    (tmp_path / "audit_freeze.txt").write_text(
        f"sha256 rules.yaml: {sha256(rules_file)}\nsha256 audit_phase_a.csv: {sha256(csv)}\n", encoding="utf-8")
    check_phase_a(tmp_path, rules_file)                       # khớp → không lỗi
    csv.write_text("feature\ny\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_phase_a(tmp_path, rules_file)
