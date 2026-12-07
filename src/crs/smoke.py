"""Bước 4 — smoke test: chạy thẳng features → split → LightGBM mặc định → Gini trên valid.

Mục đích là LỘ LỖI PIPELINE SỚM, không phải lấy kết quả. Gini ở đây không dùng để chọn gì cả.
Chạy:  python -m crs.smoke        (hoặc `make smoke`)
Đầu ra:
  reports/smoke_report.md         — Gini valid (tổng + theo tuần), cảnh báo nếu con số bất thường
  reports/smoke_importance.csv    — độ quan trọng (gain) của feature → Bước 6 dùng để lọc sơ bộ
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crs.config import load_config, set_seed
from crs.split import feature_columns, load

# Gini ngoài khoảng này gần như chắc chắn là có lỗi (pipeline hỏng, hoặc rò rỉ dữ liệu)
GINI_TOO_LOW, GINI_TOO_HIGH = 0.30, 0.85


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def gini_by_week(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    rows = []
    for week, g in df.assign(p=p).groupby("WEEK_NUM"):
        n_bad = int(g["target"].sum())
        rows.append({"WEEK_NUM": week, "n": len(g), "n_bad": n_bad,
                     "gini": gini(g["target"], g["p"]) if 0 < n_bad < len(g) else np.nan})
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict:
    t0 = time.time()
    set_seed(cfg["seed"])
    train, valid = load(cfg, "train"), load(cfg, "valid")
    feats = feature_columns(train)

    model = lgb.LGBMClassifier(random_state=cfg["seed"], verbose=-1)   # tham số mặc định
    model.fit(train[feats], train["target"])
    p_train = model.predict_proba(train[feats])[:, 1]
    p_valid = model.predict_proba(valid[feats])[:, 1]

    res = {
        "n_train": len(train), "n_valid": len(valid), "n_features": len(feats),
        "gini_train": gini(train["target"], p_train),
        "gini_valid": gini(valid["target"], p_valid),
        "weekly": gini_by_week(valid, p_valid),
        "importance": pd.DataFrame({
            "feature": feats,
            "gain": model.booster_.feature_importance(importance_type="gain"),
        }).sort_values("gain", ascending=False, ignore_index=True),
        "seconds": time.time() - t0,
    }
    return res


def write_report(cfg: dict, res: dict) -> Path:
    out_dir = Path(cfg["paths"]["reports"])
    res["importance"].to_csv(out_dir / "smoke_importance.csv", index=False)

    g = res["gini_valid"]
    if g < GINI_TOO_LOW:
        verdict = f"⚠ Gini valid {g:.3f} < {GINI_TOO_LOW}: nghi pipeline hỏng (sai nhãn, lệch dòng khi join…)."
    elif g > GINI_TOO_HIGH:
        verdict = f"⚠ Gini valid {g:.3f} > {GINI_TOO_HIGH}: tốt đến khó tin, nghi rò rỉ dữ liệu → xem top feature."
    else:
        verdict = f"✅ Gini valid {g:.3f} nằm trong khoảng hợp lý [{GINI_TOO_LOW}, {GINI_TOO_HIGH}]."

    w = res["weekly"]
    top = res["importance"].head(20)
    lines = [
        "# Smoke test (Bước 4)", "",
        f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}, {res['seconds']:.0f}s. LightGBM tham số mặc định. "
        "**Chỉ để kiểm tra pipeline**, không dùng con số này để chọn gì.", "",
        f"- Train: {res['n_train']:,} hồ sơ · Valid: {res['n_valid']:,} hồ sơ · {res['n_features']} feature",
        f"- Gini train: **{res['gini_train']:.3f}** · Gini valid: **{g:.3f}**",
        f"- {verdict}", "",
        "## Gini theo tuần (valid)", "",
        "| Tuần | Hồ sơ | Vỡ nợ | Gini |", "|---:|---:|---:|---:|",
    ]
    lines += [f"| {r.WEEK_NUM} | {r.n:,} | {r.n_bad} | {r.gini:.3f} |" for r in w.itertuples()]
    lines += ["", "## Top 20 feature (gain)", "", "| # | Feature | Gain |", "|---:|---|---:|"]
    lines += [f"| {i + 1} | `{r.feature}` | {r.gain:,.0f} |" for i, r in top.iterrows()]
    path = out_dir / "smoke_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = load_config()
    res = run(cfg)
    print(write_report(cfg, res).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
