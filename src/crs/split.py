"""Bước 4 — chia train / valid / OOT theo WEEK_NUM (không bao giờ chia ngẫu nhiên).

Chạy:  python -m crs.split        (hoặc `make split`)
Đầu ra:
  data/processed/splits.parquet   — case_id, WEEK_NUM, split
  reports/split_summary.md        — số hồ sơ, số vỡ nợ, tỷ lệ vỡ nợ mỗi tập

Mọi bước sau đọc dữ liệu qua load(). OOT bị "khoá": load(cfg, "oot") báo lỗi,
trừ khi gọi load(cfg, "oot", allow_oot=True) — chỉ `make oot` (Bước 9) được làm vậy.
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from crs.config import load_config
from crs.features.build import META
from crs.features.categorical import OTHER

SPLITS = ("train", "valid", "oot")


class OOTLockedError(RuntimeError):
    """Đọc OOT ngoài Bước 9 — vi phạm nguyên tắc 'OOT chỉ để đo, không để chọn'."""


def weeks(cfg: dict, split: str) -> tuple[int, int]:
    lo, hi = cfg["split"][f"{split}_weeks"]
    return int(lo), int(hi)


def split_case_sql(cfg: dict) -> str:
    """Biểu thức SQL gán nhãn tập cho từng hồ sơ theo WEEK_NUM."""
    parts = " ".join(f"WHEN WEEK_NUM BETWEEN {lo} AND {hi} THEN '{s}'"
                     for s in SPLITS for lo, hi in [weeks(cfg, s)])
    return f"CASE {parts} END"


def write_splits(cfg: dict) -> pd.DataFrame:
    """Ghi splits.parquet + bảng tóm tắt; trả về bảng tóm tắt."""
    feat = cfg["paths"]["features"]
    out = Path(feat).with_name("splits.parquet")
    con = duckdb.connect()
    con.execute(f"""
        COPY (SELECT case_id, WEEK_NUM, {split_case_sql(cfg)} AS split
              FROM read_parquet('{feat}') ORDER BY case_id)
        TO '{out}' (FORMAT parquet)
    """)
    summary = con.execute(f"""
        SELECT s.split,
               min(s.WEEK_NUM) AS week_min, max(s.WEEK_NUM) AS week_max,
               count(*) AS n, sum(f.target) AS n_bad, avg(f.target) AS default_rate
        FROM read_parquet('{out}') s
        JOIN read_parquet('{feat}') f USING (case_id)
        GROUP BY s.split
        ORDER BY min(s.WEEK_NUM)
    """).df()
    con.close()

    lines = ["# Chia tập theo thời gian (Bước 4)", "",
             "Chia theo `WEEK_NUM`, **không** chia ngẫu nhiên. OOT chỉ được đọc một lần ở Bước 9.", "",
             "| Tập | Tuần | Số hồ sơ | Số vỡ nợ | Tỷ lệ vỡ nợ |", "|---|---|---:|---:|---:|"]
    lines += [f"| {r.split} | {r.week_min}–{r.week_max} | {r.n:,} | {int(r.n_bad):,} | {r.default_rate:.2%} |"
              for r in summary.itertuples()]
    report = Path(cfg["paths"]["reports"]) / "split_summary.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def load(cfg: dict, split: str, columns: list[str] | None = None, allow_oot: bool = False,
         week_range: tuple[int, int] | None = None, with_target: bool = True) -> pd.DataFrame:
    """Đọc một tập từ features.parquet, sẵn sàng cho mô hình.

    - Số → float32 (bằng nửa RAM của float64; đủ chính xác cho mô hình).
    - Chữ → pandas category với danh sách giá trị cố định từ categorical_map.json,
      để train / valid / OOT có cùng "bảng mã" danh mục.
    - `week_range`: chỉ lấy một đoạn tuần BÊN TRONG tập (vd tuần 0–51 của train).
    - `with_target=False`: KHÔNG đọc cột nhãn (Bước 9: chấm OOT trước, ghép nhãn sau đúng 1 lần).
    Đọc theo lô 200.000 dòng, đổi kiểu từng lô (Bước 8b): bản cũ `.df()` dựng cả bảng float64 + chuỗi Python
    trước khi đổi kiểu → đỉnh RAM ~12× kết quả (3,3 GB cho train mẫu 20%, ~15 GB cho bản full).
    """
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}")
    if split == "oot" and not allow_oot:
        raise OOTLockedError("OOT đang khoá — chỉ Bước 9 (`make oot`) được đọc. "
                             "Mọi lựa chọn (biến, tham số, cut-off) phải dựa trên train + valid.")
    lo, hi = weeks(cfg, split)
    if week_range is not None:
        lo, hi = max(lo, int(week_range[0])), min(hi, int(week_range[1]))
    path = cfg["paths"]["features"]
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['duckdb'].get('load_memory_limit', '2GB')}'")
    con.execute("SET threads = 4")
    schema = {n: t for n, t, *_ in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()}
    feats = [c for c in (schema if columns is None else dict.fromkeys(columns)) if c not in META]
    # Không ORDER BY: features.parquet đã ghi sẵn theo thứ tự case_id (build.write_sorted); DuckDB giữ thứ tự file
    # (preserve_insertion_order mặc định). Sắp 1,2 triệu dòng × 300 cột ở bản full sẽ hết RAM. Kiểm lại ở cuối hàm.
    where = f"FROM read_parquet('{path}') WHERE WEEK_NUM BETWEEN {lo} AND {hi}"

    meta_cols = [c for c in META if with_target or c != "target"]
    meta = con.execute(f"SELECT {', '.join(meta_cols)} {where}").df()   # vài cột nhỏ: giữ đúng kiểu như cũ
    kept = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    # dict.fromkeys bỏ trùng: vài cột gốc vốn đã có giá trị tên "OTHER"
    cats = {c: list(dict.fromkeys(kept.get(c, []) + [OTHER])) for c in feats if schema[c] == "VARCHAR"}
    exprs = [f'"{c}"' if c in cats else f'CAST("{c}" AS DOUBLE) AS "{c}"' for c in feats]
    parts = {c: [] for c in feats}
    if feats:
        reader = con.execute(f"SELECT {', '.join(exprs)} {where}").to_arrow_reader(200_000)
        for batch in reader:
            for i, c in enumerate(feats):
                col = batch.column(i)
                if c in cats:      # mã theo ĐÚNG thứ tự trong categorical_map (giá trị lạ → NaN, như cũ)
                    parts[c].append(pd.Categorical(col.to_pandas(), categories=cats[c]).codes)
                else:              # NULL → NaN, rồi float32
                    parts[c].append(col.to_numpy(zero_copy_only=False).astype(np.float32))
    con.close()

    if not (np.diff(meta["case_id"].to_numpy()) > 0).all():
        raise RuntimeError(f"{path} không sắp theo case_id — dựng lại feature (build.write_sorted)")
    data = {c: meta[c].to_numpy() for c in meta_cols}
    for c in feats:
        chunks = parts.pop(c)
        arr = np.concatenate(chunks) if chunks else np.array([], np.int8 if c in cats else np.float32)
        data[c] = pd.Categorical.from_codes(arr, categories=cats[c]) if c in cats else arr
    return pd.DataFrame(data, copy=False)       # copy=False: mỗi cột giữ mảng riêng, không chép thêm một lần


def view(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Bảng chỉ gồm `cols`, DÙNG CHUNG bộ nhớ với df (df[cols] sẽ chép cả bảng — 1,3 GB với train bản full)."""
    return pd.DataFrame({c: df[c] for c in cols}, copy=False)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Mọi cột trừ META (case_id, WEEK_NUM, target, date_decision)."""
    return [c for c in df.columns if c not in META]


def main() -> None:
    cfg = load_config()
    summary = write_splits(cfg)
    print(summary.to_string(index=False))
    print(f"→ {Path(cfg['paths']['features']).with_name('splits.parquet')}")


if __name__ == "__main__":
    main()
