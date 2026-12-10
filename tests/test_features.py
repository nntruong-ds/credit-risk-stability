"""Kiểm tra Bước 3 — bảng feature — trên bộ dữ liệu giả (tests/conftest.py)."""
import json

import pandas as pd
import pytest
from conftest import N_CASES

from crs.features.build import META, build


@pytest.fixture
def feats(cfg, tmp_path):
    cfg["dev_sample_mod"] = None          # dùng đủ 1000 hồ sơ cho dễ kiểm tra từng con số
    out = build(cfg, gen_dir=tmp_path / "generated")
    return pd.read_parquet(out), cfg


def test_one_row_per_case_and_no_case_lost(feats):
    df, _ = feats
    assert len(df) == N_CASES
    assert df["case_id"].is_unique


def test_no_absolute_dates_and_no_month(feats):
    df, _ = feats
    assert "MONTH" not in df.columns
    for c in df.columns:
        if c in META or not c.endswith("D"):
            continue
        assert "days_" in c, f"{c}: cột ngày chưa đổi thành số ngày"
        assert pd.api.types.is_numeric_dtype(df[c]), f"{c}: còn dạng chữ"


def test_dates_become_days_before_decision(feats):
    df, _ = feats
    assert (df["days_event_0D"].dropna() == 30).all()          # depth 0: event = decision − 30 ngày
    assert (df["cba1_mindays_event_0D"].dropna() == 30).all()  # depth 1


def test_left_join_keeps_cases_without_cb(feats):
    df, _ = feats
    no_cb = df["case_id"] % 10 == 0
    assert (df.loc[no_cb, "has_cb"] == 0).all()
    assert (df.loc[~no_cb, "has_cb"] == 1).all()


def test_versioned_tax_columns_are_coalesced(feats):
    df, _ = feats
    cb = df[df["has_cb"] == 1]
    v2 = cb["case_id"] % 3 == 0
    v1_only = ~v2 & (cb["case_id"] % 2 == 0)
    assert (cb.loc[v2, "taxv12_pmtcount_L"] == 2.0).all()        # ưu tiên phiên bản mới
    assert (cb.loc[v1_only, "taxv12_pmtcount_L"] == 1.0).all()   # thiếu mới → lấy cũ
    assert "pmtcount_693L" not in df.columns and "birthdate_574D" not in df.columns


def test_depth1_aggregates(feats):
    df, _ = feats
    assert (df["cba1_n_rows"] == 1).all()          # 3 dòng giả, 2 dòng bị lọc point-in-time (xem test dưới)
    flag = df["cba1_mean_flag_0L"].dropna()        # shard 1 không có cột này → NaN
    assert len(flag) > 0 and flag.between(0, 1).all()


def test_rare_categories_learned_on_train_only(feats):
    df, cfg = feats
    vals = set(df["cat_0M"].dropna())
    assert "rare" not in vals and "OTHER" in vals   # < min_count trong train → OTHER
    assert "late" not in vals                       # chỉ phổ biến ngoài train → vẫn OTHER
    kept = json.loads(open(cfg["paths"]["categorical_map"], encoding="utf-8").read())
    assert kept["cat_0M"] == ["common"]


def test_point_in_time_filter_drops_future_records(feats):
    df, _ = feats
    has_prev = df["prev1_n_rows"].notna()
    assert has_prev.any()
    assert (df.loc[has_prev, "prev1_n_rows"] == 2).all()        # 3 dòng giả, 1 dòng tạo sau quyết định
    assert (df["prev1_maxdays_creationdate_885D"].dropna() >= 0).all()


def test_point_in_time_filter_bureau_strict(feats):
    """Bản v2: hợp đồng bureau bắt đầu ĐÚNG ngày quyết định hoặc sau đó đều bị bỏ (strict <), cả hai loại hợp đồng."""
    df, _ = feats
    assert (df["cba1_n_rows"] == 1).all()
    assert (df["cba1_mindays_dateofcredstart_739D"] == 100).all()
    assert df["cba1_mindays_dateofcredstart_181D"].isna().all()


def test_row_filter_sql_lists_every_event_date():
    from crs.features.build import EVENT_DATES, row_filter
    for table, cols in EVENT_DATES.items():
        sql = row_filter(table)
        assert all(f"t.{c} AS DATE) < b.date_decision" in sql for c in cols)
    assert row_filter("person_1") is None
