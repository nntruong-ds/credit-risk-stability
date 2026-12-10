"""Bộ dữ liệu giả cùng tên file, cùng kiểu cột với Kaggle — dùng chung cho mọi test (không cần dữ liệu thật)."""
import re

import duckdb
import pytest
import yaml

from crs.config import DEFAULT_CONFIG, load_config

N_CASES = 1000

# tên file Kaggle → số cột num_group (depth)
FILES = {
    "train_static_0_0": 0, "train_static_0_1": 0, "train_static_cb_0": 0,
    "train_applprev_1_0": 1, "train_applprev_1_1": 1, "train_person_1": 1,
    "train_credit_bureau_a_1_0": 1, "train_credit_bureau_a_1_1": 1, "train_credit_bureau_b_1": 1,
    "train_tax_registry_a_1": 1, "train_tax_registry_b_1": 1, "train_tax_registry_c_1": 1,
    "train_deposit_1": 1, "train_debitcard_1": 1, "train_other_1": 1,
    "train_applprev_2": 2, "train_person_2": 2,
    "train_credit_bureau_a_2_0": 2, "train_credit_bureau_a_2_1": 2, "train_credit_bureau_b_2": 2,
}

# static_cb_0: các cột "đổi phiên bản" mà sql/10_base_static.sql gọi đích danh
CB_VERSIONED = """,
    CASE WHEN range % 2 = 0 THEN '2018-12-01' END AS responsedate_1012D,
    CASE WHEN range % 3 = 0 THEN '2018-11-01' END AS responsedate_4527233D,
    CASE WHEN range % 2 = 0 THEN 1.0 END AS pmtcount_693L,
    CASE WHEN range % 3 = 0 THEN 2.0 END AS pmtcount_4527229L,
    1.0 AS pmtaverage_3A, 2.0 AS pmtaverage_4527227A,
    '2018-01-01' AS assignmentdate_238D, '2018-02-01' AS assignmentdate_4527235D,
    '1990-01-01' AS birthdate_574D"""


def _date(expr: str) -> str:
    """Ngày dạng chữ 'YYYY-MM-DD' như dữ liệu Kaggle."""
    return f"strftime({expr}, '%Y-%m-%d')"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    con = duckdb.connect()
    decision = "DATE '2019-01-01' + CAST(range % 92 * 7 AS INTEGER)"
    con.execute(f"""
        COPY (SELECT range AS case_id, {_date(decision)} AS date_decision,
                     range % 92 AS WEEK_NUM, 201901 + (range % 92) // 4 AS MONTH,
                     CAST(range % 30 = 0 AS INTEGER) AS target
              FROM range({N_CASES})) TO '{raw}/train_base.parquet'
    """)
    for name, depth in FILES.items():
        shard = int(name[-1]) if re.search(r"_\d_\d$", name) else 0
        # mỗi shard giữ một nửa case_id → giống Kaggle chia file theo case_id
        keep = f"range % 2 = {shard % 2}" if re.search(r"_\d_\d$", name) else "TRUE"
        if name == "train_static_cb_0":
            keep = "range % 10 <> 0"                       # 10% hồ sơ không có dữ liệu cb
        groups = "".join(f", g{i} AS num_group{i + 1}" for i in range(depth))
        rows = " CROSS JOIN range(3) r(g0)" if depth >= 1 else ""
        rows += " CROSS JOIN range(2) r2(g1)" if depth == 2 else ""
        extra = CB_VERSIONED if name == "train_static_cb_0" else ""
        if name.startswith("train_applprev_1"):   # bản ghi g0 = 2 tạo 5 ngày SAU quyết định → phải bị lọc
            extra = (f", CASE WHEN g0 = 2 THEN {_date(f'({decision}) + INTERVAL 5 DAY')} "
                     f"ELSE {_date(f'({decision}) - INTERVAL 10 DAY')} END AS creationdate_885D, "
                     f"CASE WHEN g0 = 0 THEN 'D' ELSE 'K' END AS status_219L")
        if name.startswith("train_credit_bureau_a_1"):
            # g0 = 0: hợp đồng mở 100 ngày trước → giữ; g0 = 1: mở ĐÚNG ngày quyết định → bỏ (strict <);
            # g0 = 2: hợp đồng đã đóng nhưng bắt đầu 3 ngày SAU quyết định → bỏ
            extra = (f", CASE WHEN g0 = 0 THEN {_date(f'({decision}) - INTERVAL 100 DAY')} "
                     f"WHEN g0 = 1 THEN {_date(decision)} END AS dateofcredstart_739D, "
                     f"CASE WHEN g0 = 2 THEN {_date(f'({decision}) + INTERVAL 3 DAY')} END AS dateofcredstart_181D")
        con.execute(f"""
            COPY (SELECT range AS case_id{groups},
                         random() AS amount_{shard}A,
                         {_date(f"({decision}) - INTERVAL 30 DAY")} AS event_{shard}D,
                         CASE WHEN range < 5 THEN 'rare'
                              WHEN range % 92 >= 60 THEN 'late'
                              ELSE 'common' END AS cat_{shard}M,
                         range % 2 = 0 AS flag_{shard}L
                         {extra}
                  FROM range({N_CASES}){rows} WHERE {keep})
            TO '{raw}/{name}.parquet'
        """)
    con.close()

    data = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    data["paths"].update(raw=str(raw), duckdb=str(tmp_path / "credit.duckdb"), reports=str(tmp_path / "reports"),
                         features=str(tmp_path / "features.parquet"),
                         categorical_map=str(tmp_path / "categorical_map.json"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("CRS_CONFIG", str(path))
    return load_config()
