"""Khung đánh giá chung — mọi con số từ Bước 5 đến Bước 9 đều đi qua đây.

Nguyên tắc: không báo một con số trần. Gini luôn kèm khoảng tin cậy (bootstrap);
so hai mô hình thì dùng paired bootstrap (cùng mẫu rút lại cho cả hai) để biết chênh lệch có thật không.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_BAD_PER_PERIOD = 30   # tuần có ít ca vỡ nợ hơn thế này → Gini chủ yếu là nhiễu, gộp theo tháng


def gini(y, p) -> float:
    """Gini = 2·AUC − 1. Trả NaN nếu y chỉ có một lớp."""
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return 2 * roc_auc_score(y, p) - 1


def ks(y, p) -> float:
    """Khoảng cách lớn nhất giữa phân phối điểm của nhóm xấu và nhóm tốt."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    y = y[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def oe(y, p) -> float:
    """O/E = tỷ lệ vỡ nợ quan sát / PD dự báo trung bình. ≈ 1 là xác suất đúng mức."""
    return float(np.mean(y) / np.mean(p))


def bootstrap_ci(y, p, metric=gini, n: int = 500, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Khoảng tin cậy (1−alpha) của metric: rút lại có hoàn lại n lần."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = [metric(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_diff_ci(y, p_a, p_b, metric=gini, n: int = 500, seed: int = 42) -> dict:
    """Chênh lệch metric(B) − metric(A) trên CÙNG các mẫu rút lại.

    Nếu khoảng tin cậy của chênh lệch chứa 0 → chưa đủ bằng chứng B khác A.
    """
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[i], p_b[i]) - metric(y[i], p_a[i]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": metric(y, p_b) - metric(y, p_a), "lo": float(lo), "hi": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


def by_period(df: pd.DataFrame, p, period: str = "WEEK_NUM") -> pd.DataFrame:
    """Gini, O/E theo từng kỳ (tuần hoặc tháng). df cần cột target và cột kỳ."""
    rows = []
    for k, g in df.assign(_p=np.asarray(p)).groupby(period):
        n_bad = int(g["target"].sum())
        rows.append({period: k, "n": len(g), "n_bad": n_bad,
                     "gini": gini(g["target"], g["_p"]), "oe": oe(g["target"], g["_p"]),
                     "reliable": n_bad >= MIN_BAD_PER_PERIOD})
    return pd.DataFrame(rows)


def gini_stability(weekly: pd.DataFrame) -> float:
    """Metric của cuộc thi: mean(gini) + 88·min(0, a) − 0,5·std(phần dư), a = hệ số góc của gini theo tuần."""
    w = weekly.dropna(subset=["gini"])
    x, g = w["WEEK_NUM"].to_numpy(float), w["gini"].to_numpy(float)
    a, b = np.polyfit(x, g, 1)
    resid = g - (a * x + b)
    return float(g.mean() + 88 * min(0.0, a) - 0.5 * resid.std())


def month_of(df: pd.DataFrame) -> pd.Series:
    """Tháng (YYYY-MM) từ date_decision — dùng để gộp khi tuần quá ít ca vỡ nợ."""
    return pd.to_datetime(df["date_decision"]).dt.to_period("M").astype(str)


def evaluate(df: pd.DataFrame, p, name: str = "", n_boot: int = 500) -> dict:
    """Bộ chỉ số đầy đủ cho một tập: Gini ± CI, KS, Brier, O/E, Gini theo tuần + tháng, gini_stability."""
    y = df["target"].to_numpy()
    lo, hi = bootstrap_ci(y, p, n=n_boot)
    weekly = by_period(df, p, "WEEK_NUM")
    monthly = by_period(df.assign(month=month_of(df)), p, "month")
    return {
        "name": name, "n": len(df), "n_bad": int(y.sum()),
        "gini": gini(y, p), "gini_lo": lo, "gini_hi": hi,
        "ks": ks(y, p), "brier": brier(y, p), "oe": oe(y, p),
        "gini_stability": gini_stability(weekly) if weekly["gini"].notna().sum() >= 3 else np.nan,
        "weekly": weekly, "monthly": monthly,
    }


def summary_row(res: dict) -> dict:
    """Một dòng gọn để đưa vào bảng so sánh / ablation."""
    return {k: res[k] for k in ("name", "n", "n_bad", "gini", "gini_lo", "gini_hi", "ks", "brier", "oe", "gini_stability")}
