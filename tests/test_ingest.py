"""Kiểm tra Bước 1 trên bộ dữ liệu giả (tests/conftest.py)."""
from conftest import N_CASES

from crs.data import ingest


def test_every_parquet_file_has_a_view(cfg):
    globs = ingest.view_globs(ingest.render_views_sql(cfg))
    assert ingest.uncovered_files(cfg["paths"]["raw"], globs) == []


def test_sharded_tables_are_unioned_and_depth_detected(cfg):
    con = ingest.connect(cfg)
    ingest.create_views(con, cfg)
    rows = {r["table"]: r for r in ingest.summarize(con, ingest.view_globs(ingest.render_views_sql(cfg)))}
    assert rows["static_0"]["n_files"] == 2
    assert rows["static_0"]["n_rows"] == N_CASES          # 2 shard, mỗi shard một nửa
    cols = [c[0] for c in con.execute("DESCRIBE static_0").fetchall()]
    assert "amount_0A" in cols and "amount_1A" in cols    # union_by_name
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
