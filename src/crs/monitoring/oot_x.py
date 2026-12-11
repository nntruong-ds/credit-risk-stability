"""Bước 10 — đọc X của OOT (KHÔNG nhãn) để chạy lại giám sát dữ liệu. Decision log #33.

Là module thứ hai (sau src/crs/oot.py) được gọi load(..., allow_oot=True) — test AST kiểm đúng 2 file.
Chỉ chạy được SAU khi Bước 9 đã đóng (đã ghép nhãn); chỉ trả tỷ lệ thiếu theo tuần, không case_id, không nhãn.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from crs.monitoring.checks import weekly_missing
from crs.oot import _log, paths
from crs.split import load


def weekly_missing_oot(cfg: dict, feats: list[str]) -> pd.DataFrame:
    log = paths(cfg)["freeze"]
    if not log.exists() or "S2 ghép nhãn" not in log.read_text(encoding="utf-8"):
        raise SystemExit("Bước 9 chưa đóng (chưa ghép nhãn OOT) → chưa được đọc X của OOT cho giám sát")
    d = load(cfg, "oot", columns=feats, allow_oot=True, with_target=False)
    out = weekly_missing(d, feats)
    _log(log, f"giám sát đọc X OOT (không nhãn) lúc {datetime.now():%Y-%m-%d %H:%M:%S}: "
              f"{len(d):,} hồ sơ × {len(feats)} biến → chỉ tỷ lệ thiếu theo tuần ({len(out)} tuần)")
    return out
