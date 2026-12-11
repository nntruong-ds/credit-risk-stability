"""Ví dụ MINH HOẠ bằng VND: chênh lệch champion vs challenger quy ra tiền — CHỈ trên valid (tuần 60–74), không đọc OOT.

Mọi con số là GIẢ ĐỊNH trên dữ liệu Kaggle (không phải khách hàng hay ngân hàng thật):
  - quy mô: 1.000 tỷ VND giải ngân (nhóm được duyệt); chỉ dùng TỶ LỆ trên dư nợ nên đơn vị tiền của Kaggle không quan trọng;
  - lợi nhuận mỗi đồng = margin nếu không vỡ nợ, −LGD nếu vỡ nợ (như Bước 8, business/cutoff.profit_curve);
  - champion: luật đã khoá (điểm ≥ cut-off); challenger: LightGBM duyệt ĐÚNG SỐ hồ sơ như champion (cùng tỷ lệ duyệt).
CI: bootstrap theo tuần (rút lại tuần, 500 lần) — vì vỡ nợ tương quan trong cùng tuần.

  CRS_CONFIG=configs/config_full.yaml python -m crs.business.illustrate     (hoặc `make business`)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crs.models.calibrate import apply_calibration
from crs.oot import _cfg, paths

BOOK_BN = 1_000                                    # tỷ VND giải ngân — GIẢ ĐỊNH để quy đổi
MARGINS, LGDS = (0.06, 0.10, 0.14), (0.45, 0.65, 0.85)


def vn(x: float, fmt: str = ",.0f") -> str:
    """Số kiểu Việt Nam: dấu chấm ngăn hàng nghìn, dấu phẩy thập phân."""
    return format(x, fmt).replace(",", "X").replace(".", ",").replace("X", ".")


def week_sums(df: pd.DataFrame, approve: np.ndarray, margin: float, lgd: float) -> pd.DataFrame:
    """Theo tuần: dư nợ được duyệt, lãi, lỗ thực tế, lỗ kỳ vọng (PD sản xuất của chính mô hình)."""
    e = df["ead"].to_numpy() * approve
    y = df["target"].to_numpy()
    out = pd.DataFrame({"WEEK_NUM": df["WEEK_NUM"].to_numpy(), "ead": e, "gain": margin * e * (1 - y),
                        "loss": lgd * e * y, "el": lgd * e * df["_pd"].to_numpy()})
    return out.groupby("WEEK_NUM").sum()


def rates(s: pd.DataFrame) -> dict:
    tot = s.sum()
    return {"profit": (tot["gain"] - tot["loss"]) / tot["ead"], "loss": tot["loss"] / tot["ead"], "el": tot["el"] / tot["ead"]}


def compare(df: pd.DataFrame, champ: np.ndarray, chal: np.ndarray, pd_c: np.ndarray, pd_l: np.ndarray,
            margin: float, lgd: float, n_boot: int = 500, seed: int = 42) -> dict:
    a = week_sums(df.assign(_pd=pd_c), champ, margin, lgd)
    b = week_sums(df.assign(_pd=pd_l), chal, margin, lgd)
    ra, rb = rates(a), rates(b)
    rng, weeks = np.random.default_rng(seed), a.index.to_numpy()
    diffs = []
    for _ in range(n_boot):
        w = rng.choice(weeks, len(weeks))
        diffs.append(rates(b.loc[w])["profit"] - rates(a.loc[w])["profit"])
    return {"margin": margin, "lgd": lgd, "champ_profit": ra["profit"], "chal_profit": rb["profit"],
            "champ_loss": ra["loss"], "chal_loss": rb["loss"], "champ_el": ra["el"], "chal_el": rb["el"],
            "diff": rb["profit"] - ra["profit"], "diff_lo": float(np.percentile(diffs, 2.5)),
            "diff_hi": float(np.percentile(diffs, 97.5))}


def main() -> None:
    cfg = _cfg()
    P = paths(cfg)
    cal = json.loads((P["mod"] / "calibration.json").read_text(encoding="utf-8"))
    clip = 1e-6
    v = pd.read_parquet(P["preds_0_74"]).query("split == 'valid'").reset_index(drop=True)
    v["ead"] = v["ead"].fillna(v["ead"].median())
    pd_c = apply_calibration(v["p_scorecard"], **{k: cal["calibration"]["scorecard"][k] for k in ("a", "b")}, clip=clip)
    pd_l = apply_calibration(v["p_lgbm"], **{k: cal["calibration"]["lgbm"][k] for k in ("a", "b")}, clip=clip)
    champ = (v["score_scorecard"] >= cal["cutoff"]["scorecard_score"]).to_numpy()
    chal = np.zeros(len(v), bool)
    chal[np.argsort(pd_l, kind="stable")[:champ.sum()]] = True                 # cùng số hồ sơ được duyệt
    eco = cfg["economics"]
    base = compare(v, champ, chal, pd_c, pd_l, eco["base_margin"], eco["base_lgd"])
    grid = pd.DataFrame([compare(v, champ, chal, pd_c, pd_l, m, l, n_boot=200) for m in MARGINS for l in LGDS])
    grid.to_csv(P["rep"] / "business_illustration.csv", index=False)

    bn = lambda x: vn(x * BOOK_BN, "+,.1f")
    pct = lambda x, d=2: vn(100 * x, f".{d}f") + "%"
    swap_in, swap_out = chal & ~champ, champ & ~chal
    y = v["target"].to_numpy()
    L = ["# Ví dụ MINH HOẠ bằng VND — champion vs challenger (chỉ valid, mọi số là giả định)", "",
         f"Valid tuần 60–74: {vn(len(v))} hồ sơ, tỷ lệ vỡ nợ {pct(y.mean())} (giai đoạn vỡ nợ CAO hơn train và OOT). "
         f"Quy mô giả định: **{vn(BOOK_BN)} tỷ VND giải ngân**. Margin {vn(eco['base_margin'], '.2f')}, "
         f"LGD {vn(eco['base_lgd'], '.2f')} (giả định Bước 8). "
         "Không phải dữ liệu hay lợi nhuận của ngân hàng nào.", "",
         f"Cùng tỷ lệ duyệt {pct(champ.mean(), 1)}: LightGBM nhận thêm {vn(swap_in.sum())} hồ sơ scorecard từ chối "
         f"(vỡ nợ {pct(y[swap_in].mean(), 1)}) và loại {vn(swap_out.sum())} hồ sơ scorecard duyệt (vỡ nợ {pct(y[swap_out].mean(), 1)}).", "",
         "| Trên 1.000 tỷ VND giải ngân | Scorecard (champion) | LightGBM (challenger) | Chênh |", "|---|---:|---:|---:|",
         f"| Lỗ thực tế do vỡ nợ (tỷ) | {bn(-base['champ_loss'])} | {bn(-base['chal_loss'])} | {bn(base['champ_loss'] - base['chal_loss'])} |",
         f"| Lỗ kỳ vọng theo PD của mô hình (tỷ) | {bn(-base['champ_el'])} | {bn(-base['chal_el'])} | — |",
         f"| Lợi nhuận thực tế (tỷ) | {bn(base['champ_profit'])} | {bn(base['chal_profit'])} | **{bn(base['diff'])}** |", "",
         f"CI 95% của chênh lợi nhuận (bootstrap theo tuần): {bn(base['diff_lo'])} … {bn(base['diff_hi'])} tỷ.", "",
         "## Độ nhạy theo giả định (chênh lợi nhuận LightGBM − scorecard, tỷ VND / 1.000 tỷ)", "",
         "| Margin \\ LGD | " + " | ".join(vn(l, ".2f") for l in LGDS) + " |", "|---|" + "---:|" * len(LGDS)]
    for m in MARGINS:
        r = grid[grid["margin"] == m].set_index("lgd")
        L.append(f"| {vn(m, '.2f')} | " + " | ".join(f"{bn(r.loc[l, 'diff'])} ({bn(r.loc[l, 'diff_lo'])}…{bn(r.loc[l, 'diff_hi'])})" for l in LGDS) + " |")
    L += ["", "**Cách đọc:** chênh dương = LightGBM có lãi hơn ở CÙNG tỷ lệ duyệt. Con số chỉ để minh hoạ quy mô, không phải "
          "dự báo lợi nhuận; trên OOT (Bước 9) chỉ báo cáo swap-set theo tỷ lệ vỡ nợ, không quy ra tiền.",
          f"Lỗ kỳ vọng ({pct(base['champ_el'])}) so với lỗ thực tế ({pct(base['champ_loss'])}) trên dư nợ: "
          "valid là giai đoạn vỡ nợ cao, PD được neo theo mức tuần 0–74 nên lệch là có thể."]
    out = P["rep"] / "business_illustration.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
