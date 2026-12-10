"""Bước 8 — chuyển PD thành quyết định: PD hoà vốn, cut-off, vùng thẩm định thủ công, đường lợi nhuận.

Lợi nhuận một khoản (GIẢ ĐỊNH, xem config.economics): khoản tốt +margin × EAD, khoản vỡ nợ −LGD × EAD, EAD = số tiền vay.
Duyệt khoản có PD < PD* = margin / (margin + LGD): tại đó lợi nhuận kỳ vọng (1 − PD)·m − PD·LGD = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def breakeven_pd(margin: float, lgd: float) -> float:
    """PD hoà vốn: (1 − p)·m = p·LGD ⇔ p = m / (m + LGD)."""
    return margin / (margin + lgd)


def logit(p):
    return np.log(p / (1 - p))


def pd_to_score(pd_: float, offset: float, factor: float) -> float:
    """Thang điểm scorecard: điểm = offset + factor · ln(odds tốt/xấu) = offset − factor · logit(PD)."""
    return offset - factor * logit(pd_)


def score_to_pd(score: float, offset: float, factor: float) -> float:
    return 1 / (1 + np.exp((score - offset) / factor))


def approval_at(pd_: np.ndarray, cut: float) -> float:
    """Tỷ lệ hồ sơ được duyệt khi duyệt mọi PD < cut."""
    return float(np.mean(np.asarray(pd_) < cut))


def pd_at_approval(pd_: np.ndarray, rate: float) -> float:
    """Ngưỡng PD để duyệt đúng `rate` hồ sơ an toàn nhất (dùng cho challenger ở cùng tỷ lệ duyệt)."""
    return float(np.quantile(np.asarray(pd_), rate))


def review_zone(pd_: np.ndarray, cut: float, width_pp: float) -> tuple[float, float]:
    """Vùng thẩm định thủ công: ±width_pp điểm tỷ lệ duyệt quanh cut-off → khoảng PD [lo, hi)."""
    rate = approval_at(pd_, cut)
    return pd_at_approval(pd_, max(rate - width_pp / 100, 0)), pd_at_approval(pd_, min(rate + width_pp / 100, 1))


def profit_curve(y: np.ndarray, pd_: np.ndarray, ead: np.ndarray, margin: float, lgd: float,
                 step: float = 0.01) -> pd.DataFrame:
    """Theo từng tỷ lệ duyệt (bước `step`, duyệt hồ sơ PD thấp nhất trước):
    bad rate cộng dồn, bad rate BIÊN (của nhóm vừa thêm vào), PD biên, lợi nhuận thực tế và kỳ vọng (theo PD)."""
    order = np.argsort(pd_, kind="stable")
    y, p, e = np.asarray(y)[order], np.asarray(pd_)[order], np.asarray(ead)[order]
    realised = np.where(y == 1, -lgd * e, margin * e)
    expected = (1 - p) * margin * e - p * lgd * e
    n, rows, prev = len(y), [], 0
    for rate in np.arange(step, 1 + 1e-9, step):
        k = int(round(rate * n))
        sl = slice(prev, k)
        rows.append({"approval": round(rate, 4), "cut_pd": p[k - 1], "bad_rate_cum": y[:k].mean(),
                     "bad_rate_marginal": y[sl].mean(), "pd_marginal": p[sl].mean(), "n_bad_marginal": int(y[sl].sum()),
                     "profit_realised": realised[:k].sum(), "profit_expected": expected[:k].sum()})
        prev = k
    return pd.DataFrame(rows)


def profit_grid(y, pd_, ead, margins, lgds) -> pd.DataFrame:
    """Độ nhạy: với mỗi cặp (margin, LGD) — PD*, tỷ lệ duyệt tại PD*, lợi nhuận thực tế tại đó (tính trên 1 đơn vị EAD)."""
    y, pd_, ead = map(np.asarray, (y, pd_, ead))
    rows = []
    for m in margins:
        for l in lgds:
            cut = breakeven_pd(m, l)
            ok = pd_ < cut
            rows.append({"margin": m, "lgd": l, "pd_star": cut, "approval": ok.mean(),
                         "profit_per_ead": np.where(y[ok] == 1, -l, m).dot(ead[ok]) / ead.sum()})
    return pd.DataFrame(rows)
