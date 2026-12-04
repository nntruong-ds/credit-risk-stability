"""Bước 1 — tạo VIEW DuckDB trên các file parquet Kaggle và in bảng tóm tắt.

Chạy:  python -m crs.data.ingest        (hoặc `make data`)
Đầu ra:
  data/interim/credit.duckdb          — chỉ chứa định nghĩa VIEW, gần như 0 byte dữ liệu
  reports/table_summary.md / .csv     — tên bảng, số dòng, số cột, depth, số file
"""
from __future__ import annotations

import csv
import glob
import re
from pathlib import Path

import duckdb

from crs.config import ROOT, load_config

VIEWS_SQL = ROOT / "sql" / "00_views.sql"


def connect(cfg: dict, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Mở file DuckDB của dự án với giới hạn RAM/luồng lấy từ config."""
    db_path = Path(cfg["paths"]["duckdb"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=read_only)
    con.execute(f"SET memory_limit = '{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['duckdb']['threads'])}")
    return con


def render_views_sql(cfg: dict) -> str:
    """Thay ${RAW} (đường dẫn tuyệt đối) và ${BASE_FILTER} (mẫu dev) vào template."""
    mod = cfg.get("dev_sample_mod")
    base_filter = f"WHERE hash(case_id) % {int(mod)} = 0" if mod else ""
    sql = VIEWS_SQL.read_text(encoding="utf-8")
    return sql.replace("${RAW}", str(cfg["paths"]["raw"])).replace("${BASE_FILTER}", base_filter)


def create_views(con: duckdb.DuckDBPyConnection, cfg: dict) -> list[str]:
    con.execute(render_views_sql(cfg))
    return [r[0] for r in con.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY view_name"
    ).fetchall()]


def view_globs(sql: str) -> dict[str, str]:
    """{tên view: glob file} — đọc từ chính câu SQL đã render."""
    pattern = re.compile(r"VIEW\s+(\w+)\s+AS\s+SELECT \* FROM read_parquet\('([^']+)'", re.S)
    return dict(pattern.findall(sql))


def uncovered_files(raw: Path, globs: dict[str, str]) -> list[str]:
    """File parquet trong thư mục raw mà không view nào đọc tới → báo để không bỏ sót bảng."""
    covered = {Path(f).name for g in globs.values() for f in glob.glob(g)}
    return sorted(p.name for p in raw.glob("*.parquet") if p.name not in covered)


def summarize(con: duckdb.DuckDBPyConnection, globs: dict[str, str]) -> list[dict]:
    """Mỗi view: số dòng, số cột, depth (= số cột num_group*), số file nguồn.

    Đếm trên file gốc (không qua filter mẫu) để thấy kích thước thật của dữ liệu.
    """
    rows = []
    for name, g in globs.items():
        src = f"read_parquet('{g}', union_by_name = true)"
        cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
        n_rows = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
        depth = sum(c.startswith("num_group") for c in cols)
        rows.append({
            "table": name,
            "depth": "base" if name == "base" else depth,
            "n_files": len(glob.glob(g)),
            "n_rows": n_rows,
            "n_cols": len(cols),
        })
    return sorted(rows, key=lambda r: (str(r["depth"]) != "base", str(r["depth"]), r["table"]))


def base_stats(con: duckdb.DuckDBPyConnection) -> dict:
    """Con số kiểm tra nhanh trên view base (đã áp mẫu dev nếu có)."""
    q = """
        SELECT count(*)                AS n_rows,
               count(DISTINCT case_id) AS n_case_id,
               min(WEEK_NUM)           AS week_min,
               max(WEEK_NUM)           AS week_max,
               min(date_decision)      AS date_min,
               max(date_decision)      AS date_max,
               avg(target)             AS default_rate
        FROM base
    """
    cur = con.execute(q)
    return dict(zip([d[0] for d in cur.description], cur.fetchone()))


def write_summary(rows: list[dict], stats: dict, missing: list[str], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "table_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Tóm tắt dữ liệu thô (Bước 1)", "",
             "| Bảng | Depth | Số file | Số dòng | Số cột |", "|---|---|---:|---:|---:|"]
    lines += [f"| {r['table']} | {r['depth']} | {r['n_files']} | {r['n_rows']:,} | {r['n_cols']} |"
              for r in rows]
    lines += ["", "## View `base` (sau khi áp mẫu dev nếu có)", ""]
    lines += [f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in stats.items()]
    if missing:
        lines += ["", "## File parquet chưa có view", ""] + [f"- {m}" for m in missing]
    path = out_dir / "table_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = load_config()
    raw = Path(cfg["paths"]["raw"])
    if not (raw / "train_base.parquet").exists():
        raise SystemExit(f"Không thấy {raw}/train_base.parquet — chạy `make download` trước (Bước 0).")

    con = connect(cfg)
    views = create_views(con, cfg)
    globs = view_globs(render_views_sql(cfg))
    missing = uncovered_files(raw, globs)
    rows = summarize(con, globs)
    stats = base_stats(con)
    con.close()

    path = write_summary(rows, stats, missing, Path(cfg["paths"]["reports"]))
    print(path.read_text(encoding="utf-8"))
    print(f"Đã tạo {len(views)} view trong {cfg['paths']['duckdb']}")
    if missing:
        print(f"CẢNH BÁO: {len(missing)} file parquet chưa có view: {missing}")


if __name__ == "__main__":
    main()
