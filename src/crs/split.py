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


def load(cfg: dict, split: str, columns: list[str] | None = None, allow_oot: bool = False) -> pd.DataFrame:
    """Đọc một tập từ features.parquet, sẵn sàng cho mô hình.

    - Số → float32 (bằng nửa RAM của float64; đủ chính xác cho mô hình).
    - Chữ → pandas category với danh sách giá trị cố định từ categorical_map.json,
      để train / valid / OOT có cùng "bảng mã" danh mục.
    """
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}")
    if split == "oot" and not allow_oot:
        raise OOTLockedError("OOT đang khoá — chỉ Bước 9 (`make oot`) được đọc. "
                             "Mọi lựa chọn (biến, tham số, cut-off) phải dựa trên train + valid.")
    lo, hi = weeks(cfg, split)
    cols = "*" if columns is None else ", ".join(f'"{c}"' for c in dict.fromkeys(META + columns))
    df = duckdb.sql(f"""
        SELECT {cols} FROM read_parquet('{cfg["paths"]["features"]}')
        WHERE WEEK_NUM BETWEEN {lo} AND {hi}
        ORDER BY case_id
    """).df()

    kept = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    for c in df.columns:
        if c in META:
            continue
        if df[c].dtype == object:
            # dict.fromkeys bỏ trùng: vài cột gốc vốn đã có giá trị tên "OTHER"
            df[c] = pd.Categorical(df[c], categories=list(dict.fromkeys(kept.get(c, []) + [OTHER])))
        elif df[c].dtype == bool or pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
    return df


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
