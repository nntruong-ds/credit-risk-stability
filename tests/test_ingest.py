"""Kiểm tra Bước 1 trên bộ dữ liệu giả lập cùng cấu trúc file với Kaggle (không cần tải dữ liệu thật)."""
import re

import duckdb
import pytest
import yaml

from crs.config import DEFAULT_CONFIG, load_config
from crs.data import ingest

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


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    con = duckdb.connect()
    con.execute(f"""
        COPY (SELECT range AS case_id, DATE '2019-01-01' + CAST(range % 92 * 7 AS INTEGER) AS date_decision,
                     range % 92 AS WEEK_NUM, (range % 92) // 4 AS MONTH, CAST(range % 30 = 0 AS INTEGER) AS target
              FROM range({N_CASES})) TO '{raw}/train_base.parquet'
    """)
    for name, depth in FILES.items():
        shard = int(name[-1]) if re.search(r"_\d_\d$", name) else 0
        groups = ", ".join(f"0 AS num_group{i + 1}" for i in range(depth))
        groups = f", {groups}" if groups else ""
        # mỗi shard giữ một nửa case_id → giống Kaggle chia file theo case_id
        con.execute(f"""
            COPY (SELECT range AS case_id{groups}, random() AS amount_{shard}A
                  FROM range({N_CASES}) WHERE range % 2 = {shard % 2})
            TO '{raw}/{name}.parquet'
        """)
    con.close()

    data = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    data["paths"].update(raw=str(raw), duckdb=str(tmp_path / "credit.duckdb"), reports=str(tmp_path / "reports"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setenv("CRS_CONFIG", str(path))
    return load_config()


def test_every_parquet_file_has_a_view(cfg):
    globs = ingest.view_globs(ingest.render_views_sql(cfg))
    assert ingest.uncovered_files(cfg["paths"]["raw"], globs) == []


def test_sharded_tables_are_unioned_and_depth_detected(cfg):
    con = ingest.connect(cfg)
    ingest.create_views(con, cfg)
    rows = {r["table"]: r for r in ingest.summarize(con, ingest.view_globs(ingest.render_views_sql(cfg)))}
    assert rows["static_0"]["n_files"] == 2
    assert rows["static_0"]["n_rows"] == N_CASES          # 2 shard, mỗi shard một nửa
    assert "amount_0A" in [c[0] for c in con.execute("DESCRIBE static_0").fetchall()]
    assert "amount_1A" in [c[0] for c in con.execute("DESCRIBE static_0").fetchall()]  # union_by_name
    assert rows["credit_bureau_a_2"]["depth"] == 2
    assert rows["person_1"]["depth"] == 1
    assert rows["base"]["depth"] == "base"


def test_dev_sample_is_about_20_percent_and_deterministic(cfg):
    con = ingest.connect(cfg)
    ingest.create_views(con, cfg)
    first = con.execute("SELECT list(case_id ORDER BY case_id) FROM base").fetchone()[0]
    ingest.create_views(con, cfg)
    second = con.execute("SELECT list(case_id ORDER BY case_id) FROM base").fetchone()[0]
    assert first == second
    assert 0.15 * N_CASES < len(first) < 0.25 * N_CASES


def test_full_run_has_no_sampling(cfg):
    cfg["dev_sample_mod"] = None
    con = ingest.connect(cfg)
    ingest.create_views(con, cfg)
    stats = ingest.base_stats(con)
    assert stats["n_rows"] == stats["n_case_id"] == N_CASES
    assert (stats["week_min"], stats["week_max"]) == (0, 91)
