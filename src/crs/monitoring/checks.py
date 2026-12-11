"""Bước 10 — các phép kiểm giám sát (hàm thuần, test được). Ngưỡng lấy từ configs/monitoring_spec.yaml."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crs.evaluate.metrics import gini, psi

GREEN, AMBER, RED = "xanh", "vàng", "đỏ"


# ---------------------------------------------------------------------------------------------
# Lớp A — không cần nhãn
# ---------------------------------------------------------------------------------------------
def weekly_missing(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Tỷ lệ thiếu theo tuần: hàng = tuần, cột = biến. Biến danh mục: giá trị chưa có trong bảng mã cũng là NaN."""
    return df[feats].isna().groupby(df["WEEK_NUM"].to_numpy()).mean().rename_axis("WEEK_NUM")


def missing_thresholds(ref: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """μ, σ của tỷ lệ thiếu theo tuần trên các tuần tham chiếu → ngưỡng vàng / đỏ cho từng biến."""
    m = spec["missing"]
    mu, sd = ref.mean(), ref.std(ddof=1).fillna(0.0)
    return pd.DataFrame({"mu": mu, "sd": sd,
                         "thr_warn": np.maximum(m["floor_warn"], m["k_warn"] * sd),
                         "thr_alert": np.maximum(m["floor_alert"], m["k_alert"] * sd)}).rename_axis("feature")


def missing_status(wide: pd.DataFrame, thr: pd.DataFrame) -> pd.DataFrame:
    """Bảng dài (tuần, biến): tỷ lệ thiếu, độ lệch so với μ, trạng thái. Đúng bằng ngưỡng → chưa báo."""
    long = wide.stack().rename("rate").reset_index().rename(columns={"level_1": "feature"})
    long = long.join(thr, on="feature")
    dev = (long["rate"] - long["mu"]).abs()
    long["delta"] = long["rate"] - long["mu"]
    long["status"] = np.select([dev > long["thr_alert"], dev > long["thr_warn"]], [RED, AMBER], GREEN)
    return long[["WEEK_NUM", "feature", "rate", "mu", "delta", "status"]]


def band_status(x: float, center: float, amber: float, red: float) -> str:
    """Lệch tuyệt đối so với tâm: > red → đỏ, > amber → vàng."""
    d = abs(x - center)
    return RED if d > red else (AMBER if d > amber else GREEN)


def psi_status(x: float, warn: float, alert: float) -> str:
    """Như oot.psi_band nhưng ngưỡng đọc từ config: < warn xanh · warn–alert vàng · > alert đỏ."""
    return GREEN if x < warn else (AMBER if x <= alert else RED)


def weekly_psi(ref_bins: np.ndarray, bins: np.ndarray, weeks: np.ndarray) -> pd.Series:
    """PSI của từng tuần so với phân bố tham chiếu (nhãn nhóm đã tính sẵn)."""
    s = pd.Series(np.asarray(bins), index=np.asarray(weeks))
    return s.groupby(level=0).apply(lambda b: psi(ref_bins, b.to_numpy())).rename_axis("WEEK_NUM")


# ---------------------------------------------------------------------------------------------
# Lớp B — có nhãn, theo tháng
# ---------------------------------------------------------------------------------------------
def complete_months(dates: pd.Series) -> set[str]:
    """Tháng lịch có ĐỦ mọi ngày nằm trong khoảng [ngày đầu; ngày cuối] của dữ liệu."""
    d = pd.to_datetime(dates)
    lo, hi = d.min().normalize(), d.max().normalize()
    months = d.dt.to_period("M").unique()
    return {str(m) for m in months if m.start_time >= lo and m.end_time.normalize() <= hi}


def gini_status(g: float, n_bad: int, low_if_lt: float, min_bad: int) -> str:
    if n_bad < min_bad or np.isnan(g):
        return "không đủ"
    return "thấp" if g < low_if_lt else "ổn"


def recommend(gini_hist: list[str], oe: float, spec: dict) -> str:
    """Khuyến nghị theo bảng 2×2. Khi O/E còn 'tạm tính' (maturity_months null) chỉ dùng hàng Gini."""
    d, k = spec["decision"], spec["decision"]["consecutive_months"]
    if not gini_hist or gini_hist[-1] == "không đủ":
        return "không đủ dữ liệu"
    low = len(gini_hist) >= k and all(s == "thấp" for s in gini_hist[-k:])
    provisional = spec["performance"]["maturity_months"] is None
    lo, hi = spec["performance"]["oe_band"]
    oe_ok = provisional or lo <= oe <= hi
    if low:
        return d["table"]["gini_low_oe_ok" if oe_ok else "gini_low_oe_off"]
    if oe_ok:
        return d["table"]["gini_ok_oe_ok"]
    return d["table"]["gini_ok_oe_high" if oe > hi else "gini_ok_oe_low"]


def monthly_performance(df: pd.DataFrame, models: dict[str, tuple[str, str]], low: dict[str, float],
                        spec: dict, complete: set[str]) -> pd.DataFrame:
    """Gini (PD thô) + O/E (PD sản xuất) theo tháng. models = {tên: (cột PD thô, cột PD sản xuất)}."""
    perf = spec["performance"]
    month = pd.to_datetime(df["date_decision"]).dt.to_period("M").astype(str)
    rows, hist = [], {m: [] for m in models}
    for mo, x in df.groupby(month):
        n_bad = int(x["target"].sum())
        for m, (raw, prod) in models.items():
            g = gini(x["target"], x[raw]) if 0 < n_bad < len(x) else np.nan
            oe = float(x["target"].mean() / x[prod].mean())
            st = gini_status(g, n_bad, low[m], perf["min_bad"]) if mo in complete else "tháng thiếu ngày"
            if mo in complete:
                hist[m].append(st)
            rows.append({"month": mo, "model": m, "n": len(x), "n_bad": n_bad, "gini": g, "gini_status": st,
                         "oe": oe, "oe_note": "tạm tính", "phase": "+".join(sorted(x["phase"].unique())),
                         "recommendation": recommend(hist[m], oe, spec) if mo in complete else "không xét"})
    return pd.DataFrame(rows)
