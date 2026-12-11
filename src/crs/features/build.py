"""Bước 3 — gộp ~30 bảng thành bảng feature 1 dòng / case_id.

Chạy:  python -m crs.features.build        (hoặc `make features`)
Thứ tự:
  1. sql/00_views.sql       — view trên parquet (như Bước 1, nhưng trong DuckDB in-memory)
  2. sql/10_base_static.sql — depth 0: base + static_0 + static_cb_0
  3. depth 1               — mỗi bảng GROUP BY case_id, hàm gộp chọn theo KIỂU cột (sinh SQL tự động)
  4. ghép tất cả            — d0 LEFT JOIN từng bảng gộp
  5. cột danh mục           — gộp nhóm hiếm (học trên train) → categorical.py
Mỗi phần ghi ra parquet trung gian (data/interim/features/) rồi mới ghép: máy 15 GB RAM không
chứa nổi mọi phép gộp cùng lúc.
Đầu ra:
  data/processed/features.parquet
  sql/generated/*.sql       — đúng câu SQL đã chạy, để đọc lại / review
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from crs.config import ROOT, load_config
from crs.data.ingest import render_views_sql
from crs.features.categorical import OTHER, learn_categories

SQL_DIR = ROOT / "sql"
GEN_DIR = SQL_DIR / "generated"

# bảng depth 1 → tiền tố tên feature
DEPTH1 = {
    "applprev_1": "prev1",
    "credit_bureau_a_1": "cba1",
    "credit_bureau_b_1": "cbb1",
    "person_1": "pers1",
    "tax_registry_a_1": "taxa1",
    "tax_registry_b_1": "taxb1",
    "tax_registry_c_1": "taxc1",
    "deposit_1": "dep1",
    "debitcard_1": "card1",
    "other_1": "oth1",
}
# cột không phải feature: dùng để nối bảng, chia tập, hoặc là nhãn
META = ["case_id", "WEEK_NUM", "target", "date_decision"]
# Point-in-time: bỏ bản ghi mà sự kiện BẮT ĐẦU từ ngày quyết định trở đi — lúc duyệt vay thật chưa thể biết.
# Bước 5 chỉ lọc applprev_1 (và dùng <=). Bản v2 (rà soát PHẦN R, decision log #26) lọc mọi bảng depth 1 có ngày
# sự kiện, so sánh STRICT < (hồ sơ tạo cùng ngày có thể chính là hồ sơ đang xét). NULL thì giữ (không biết ngày).
# Không lọc theo ngày cập nhật/xử lý (refreshdate, lastupdate, recorddate…): đó là ngày chụp dữ liệu (quy tắc R2).
# credit_bureau_a_1: mô tả Kaggle của 2 cột ngày bị đặt nhầm; kiểm bằng dữ liệu: _739D luôn đi cùng ngày kết thúc
# hợp đồng ĐANG MỞ (_289D), _181D đi cùng ngày kết thúc hợp đồng ĐÃ ĐÓNG (_353D) → cả hai là ngày bắt đầu hợp đồng.
EVENT_DATES = {
    "applprev_1": ["creationdate_885D"],                              # ngày tạo hồ sơ cũ
    "credit_bureau_a_1": ["dateofcredstart_739D", "dateofcredstart_181D"],
    "credit_bureau_b_1": ["contractdate_551D"],                       # ngày ký hợp đồng đang mở
    "deposit_1": ["openingdate_313D"],                                # ngày mở tài khoản tiền gửi
    "debitcard_1": ["openingdate_857D"],                              # ngày mở thẻ
}


def row_filter(table: str, columns: list[str] | None = None) -> str | None:
    """Điều kiện WHERE giữ bản ghi có mọi ngày sự kiện < ngày quyết định (hoặc không có ngày).
    `columns`: cột thật có trong bảng (bỏ qua cột ngày không tồn tại, vd dữ liệu giả của test)."""
    cols = [c for c in EVENT_DATES.get(table, []) if columns is None or c in columns]
    conds = [f"(TRY_CAST(t.{c} AS DATE) < b.date_decision OR t.{c} IS NULL)" for c in cols]
    return " AND ".join(conds) if conds else None
# Feature tính thêm (Bước 5): thay cho cột tóm tắt static_0 có giá trị sau quyết định.
# "Số ngày từ lần bị từ chối gần nhất" tính lại từ hồ sơ cũ ĐÃ LỌC (status D ≈ bị từ chối, xem PHẦN A2).
EXTRA_AGGS = {
    "applprev_1": [
        "min(b.date_decision - TRY_CAST(t.creationdate_885D AS DATE)) "
        "FILTER (WHERE t.status_219L = 'D') AS \"prev1_mindays_reject_creationdate_885D\"",
    ],
}
NUMERIC = ("DOUBLE", "FLOAT", "BIGINT", "INTEGER", "SMALLINT", "TINYINT", "HUGEINT", "DECIMAL")


def agg_exprs(con: duckdb.DuckDBPyConnection, table: str, prefix: str) -> list[str]:
    """Danh sách biểu thức gộp cho một bảng depth 1, chọn theo kiểu dữ liệu của từng cột."""
    exprs = [f'count(*) AS "{prefix}_n_rows"']
    for name, typ, *_ in con.execute(f"DESCRIBE {table}").fetchall():
        if name in ("case_id", "num_group1"):
            continue
        col = f't."{name}"'
        if name.endswith("D") and typ == "VARCHAR":          # ngày → số ngày trước quyết định
            days = f"(b.date_decision - TRY_CAST({col} AS DATE))"
            exprs += [f'min({days}) AS "{prefix}_mindays_{name}"',   # sự kiện gần nhất
                      f'max({days}) AS "{prefix}_maxdays_{name}"']   # sự kiện xa nhất
        elif typ.startswith(NUMERIC):                           # số → lớn nhất, trung bình
            exprs += [f'max({col}) AS "{prefix}_max_{name}"',
                      f'avg({col}) AS "{prefix}_mean_{name}"']
        elif typ == "BOOLEAN":                                  # đúng/sai → tỷ lệ đúng
            exprs += [f'avg(CAST({col} AS INT)) AS "{prefix}_mean_{name}"']
        else:                                                   # chữ (danh mục) → số giá trị khác nhau + bản ghi đầu
            exprs += [f'count(DISTINCT {col}) AS "{prefix}_ndist_{name}"',
                      f'arg_min({col}, t.num_group1) AS "{prefix}_first_{name}"']
    return exprs + EXTRA_AGGS.get(table, [])


def depth1_sql(con: duckdb.DuckDBPyConnection, table: str, prefix: str, chunk: str = "") -> str:
    """Câu SELECT gộp một bảng depth 1 về 1 dòng / case_id.

    JOIN với base (đã lấy mẫu) để: (1) có date_decision tính số ngày, (2) chỉ gộp hồ sơ trong mẫu.
    `chunk` là điều kiện chọn một lô hồ sơ (xem build()); row_filter() áp thêm lọc point-in-time.
    """
    body = ",\n           ".join(agg_exprs(con, table, prefix))
    existing = [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]
    conds = [c for c in (row_filter(table, existing), chunk) if c]
    where = ("WHERE " + "\n      AND ".join(conds)) if conds else ""
    return f"""SELECT t.case_id,
           {body}
    FROM {table} t
    JOIN (SELECT case_id, CAST(date_decision AS DATE) AS date_decision FROM base) b
      ON b.case_id = t.case_id
    {where}
    GROUP BY t.case_id"""


def join_sql(parts: dict[str, Path], chunk: str = "") -> str:
    """Ghép d0 với từng bảng gộp depth 1 (đọc từ parquet trung gian). `chunk`: chỉ ghép một lô hồ sơ."""
    joins = "\n".join(f"    LEFT JOIN read_parquet('{path}') {name} USING (case_id)"
                      for name, path in parts.items() if name != "d0")
    where = f"\n    WHERE {chunk}" if chunk else ""
    return f"""SELECT *
    FROM read_parquet('{parts["d0"]}') d0
{joins}{where}"""


def copy(con: duckdb.DuckDBPyConnection, query: str, path: Path, row_group_size: int | None = None) -> None:
    """Ghi kết quả query ra parquet. Bảng RỘNG (650 cột): mỗi luồng giữ cả một row group trong RAM khi ghi
    (mặc định 122.880 dòng × 650 cột ≈ 0,6 GB/luồng) → truyền row_group_size nhỏ hơn."""
    opts = f", ROW_GROUP_SIZE {row_group_size}" if row_group_size else ""
    con.execute(f"COPY ({query}) TO '{path}' (FORMAT parquet{opts})")


def map_rare(batch: pa.RecordBatch, kept: dict[str, list[str]]) -> pa.RecordBatch:
    """Gộp nhóm hiếm trên một lô dòng (cùng quy tắc với categorical.apply_sql): NULL giữ NULL,
    giá trị trong `kept` giữ nguyên, còn lại → OTHER."""
    cols = []
    for name, col in zip(batch.schema.names, batch.columns):
        if name in kept:
            col = col.cast(pa.string())
            mapped = pc.if_else(pc.is_in(col, value_set=pa.array(kept[name], pa.string())), col, pa.scalar(OTHER))
            col = pc.if_else(pc.is_valid(col), mapped, pa.scalar(None, pa.string()))
        cols.append(col)
    return pa.RecordBatch.from_arrays(cols, names=batch.schema.names)


def write_sorted(con: duckdb.DuckDBPyConnection, table: str, kept: dict[str, list[str]], out: Path, k: int) -> None:
    """Ghi bảng feature ra MỘT file parquet, sắp theo case_id, nhóm hiếm đã gộp — mà không xử lý cả bảng một lần.

    Bản full (Bước 8b) hết RAM khi (1) ORDER BY 1,5 triệu dòng × 650 cột, (2) tính 83 biểu thức CASE … IN (…)
    trong SQL. Cách làm: chia case_id thành k/4 KHOẢNG liên tiếp; mỗi khoảng DuckDB sắp (dữ liệu thô) rồi trả từng lô
    100.000 dòng; pyarrow gộp nhóm hiếm và ghi nối tiếp vào một file.
    """
    n = max(k // 4, 1)
    lo, hi = con.execute(f"SELECT min(case_id), max(case_id) FROM {table}").fetchone()
    cuts = [lo + (hi - lo + 1) * i // n for i in range(n)] + [hi + 1]
    writer = None
    try:
        for i in range(n):
            reader = con.execute(f"SELECT * FROM {table} WHERE case_id >= {cuts[i]} AND case_id < {cuts[i + 1]} "
                                 "ORDER BY case_id").to_arrow_reader(100_000)
            for batch in reader:
                batch = map_rare(batch, kept)
                if writer is None:
                    writer = pq.ParquetWriter(out, batch.schema)
                writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()


def build(cfg: dict, gen_dir: Path = GEN_DIR) -> Path:
    t0 = time.time()
    interim = Path(cfg["paths"]["duckdb"]).parent / "features"   # parquet trung gian
    shutil.rmtree(interim, ignore_errors=True)                    # xoá lô cũ, tránh ghép nhầm
    interim.mkdir(parents=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()                     # in-memory: không khoá file credit.duckdb của notebook
    con.execute(f"SET memory_limit = '{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['duckdb']['threads'])}")
    con.execute(f"SET temp_directory = '{interim / 'tmp'}'")       # thiếu RAM thì ghi tạm ra đĩa
    con.execute("SET preserve_insertion_order = false")            # không cần giữ thứ tự dòng → đỡ RAM
    con.execute(render_views_sql(cfg))

    # 1) depth 0
    con.execute((SQL_DIR / "10_base_static.sql").read_text(encoding="utf-8"))
    parts = {"d0": interim / "d0.parquet"}
    copy(con, "SELECT * FROM d0", parts["d0"])

    # 2) depth 1: từng bảng, và trong mỗi bảng chia hồ sơ thành n_chunks lô theo case_id.
    #    Mỗi lô gộp xong ghi ra một file parquet → RAM chỉ phải chứa phép gộp của 1/n_chunks hồ sơ.
    k = int(cfg["features"]["n_chunks"])
    generated = []
    for table, prefix in DEPTH1.items():
        generated.append(f"-- {table} → agg_{prefix}\n{depth1_sql(con, table, prefix)};\n")
        folder = interim / f"agg_{prefix}"
        folder.mkdir(exist_ok=True)
        for i in range(k):
            copy(con, depth1_sql(con, table, prefix, f"t.case_id % {k} = {i}"),
                 folder / f"part_{i:02d}.parquet")
        parts[prefix] = folder / "*.parquet"
        print(f"  {table:<18} → agg_{prefix}: {time.time() - t0:.0f}s")
    (gen_dir / "20_agg_depth1.sql").write_text("\n".join(generated), encoding="utf-8")

    # 3) ghép tất cả → 1 dòng / case_id. Ghép THEO LÔ (lô i của d0 với part_i của từng bảng): bản full (Bước 8b)
    #    hết RAM khi ghép 11 bảng × 1,5 triệu hồ sơ một lần. Kết quả giống hệt, chỉ chia việc nhỏ hơn.
    raw_dir = interim / "feat_raw"
    raw_dir.mkdir()
    (gen_dir / "90_feature_table.sql").write_text(
        join_sql({k: v.name for k, v in parts.items()}) + ";\n", encoding="utf-8")
    for i in range(k):
        chunk_parts = {n: (v if n == "d0" else v.parent / f"part_{i:02d}.parquet") for n, v in parts.items()}
        copy(con, join_sql(chunk_parts, f"d0.case_id % {k} = {i}"), raw_dir / f"part_{i:02d}.parquet")
    raw = raw_dir / "*.parquet"
    print(f"  ghép {k} lô: {time.time() - t0:.0f}s")

    # 4) cột chữ = biến danh mục → gộp nhóm hiếm (học trên train)
    con.execute(f"CREATE OR REPLACE VIEW feat_raw AS SELECT * FROM read_parquet('{raw}')")
    schema = con.execute("DESCRIBE feat_raw").fetchall()
    cat_cols = [n for n, typ, *_ in schema if typ == "VARCHAR" and n not in META]
    kept = learn_categories(con, "feat_raw", cat_cols, cfg["split"]["train_weeks"],
                            cfg["categorical"]["min_count"])

    out = Path(cfg["paths"]["features"])
    out.parent.mkdir(parents=True, exist_ok=True)
    write_sorted(con, "feat_raw", kept, out, k)
    Path(cfg["paths"]["categorical_map"]).write_text(
        json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")

    n_rows, n_cases = con.execute(
        f"SELECT count(*), count(DISTINCT case_id) FROM read_parquet('{out}')").fetchone()
    n_feat = len(schema) - len(META)
    print(f"{out.name}: {n_rows:,} dòng, {n_cases:,} case_id, {n_feat} feature "
          f"({len(cat_cols)} danh mục), {out.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s")
    con.close()
    return out


def main() -> None:
    build(load_config())


if __name__ == "__main__":
    main()
