"""Bước 9 — KHÁM PHÁ SAU (không có trong configs/oot_analysis_plan.yaml → không đổi kết luận).

Câu hỏi nảy ra SAU khi thấy kết quả: vì sao Gini OOT (0,629 / 0,715) lại CAO HƠN valid (0,582 / 0,680)?
Chỉ đọc 2 file parquet đã có (preds_0_74 + preds_oot), không chấm lại, không đụng mô hình.

  CRS_CONFIG=configs/config_full.yaml python -m crs.oot_posthoc
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from crs.audit.rules import sha256
from crs.evaluate.metrics import bootstrap_ci, gini
from crs.oot import _cfg, _log, _rel, paths

WINDOWS = {"valid 60–64 (bad rate cao)": (60, 64), "valid 65–74": (65, 74), "OOT 75–91": (75, 91)}
MODELS = {"scorecard": "p_scorecard", "lgbm": "p_lgbm"}
MIN_BAD = 30


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    rows = [{"WEEK_NUM": w, "n": len(x), "n_bad": int(x.target.sum()), "bad_rate": x.target.mean(),
             **{f"gini_{m}": gini(x.target, x[c]) for m, c in MODELS.items()}}
            for w, x in d.groupby("WEEK_NUM")]
    return pd.DataFrame(rows)


def windows(d: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rows = []
    for name, (a, b) in WINDOWS.items():
        x = d[d.WEEK_NUM.between(a, b)]
        for m, c in MODELS.items():
            lo, hi = bootstrap_ci(x.target.to_numpy(), x[c].to_numpy(), gini, n=n, seed=seed)
            rows.append({"window": name, "model": m, "n": len(x), "n_bad": int(x.target.sum()),
                         "bad_rate": x.target.mean(), "gini": gini(x.target, x[c]), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = _cfg()
    P = paths(cfg)
    cols = ["WEEK_NUM", "target", *MODELS.values()]
    v = pd.read_parquet(P["preds_0_74"], columns=cols + ["split"])
    o = pd.read_parquet(P["preds"], columns=cols)
    d = pd.concat([v[v.split == "valid"][cols], o], ignore_index=True)

    w = weekly(d)
    ok = w[w.n_bad >= MIN_BAD]
    corr = {m: np.corrcoef(ok.bad_rate, ok[f"gini_{m}"])[0, 1] for m in MODELS}
    win = windows(d, n=500, seed=42)

    w.to_csv(P["rep"] / "oot_posthoc_weekly.csv", index=False)
    win.to_csv(P["rep"] / "oot_posthoc_windows.csv", index=False)
    lines = ["# Bước 9 — KHÁM PHÁ SAU: vì sao Gini OOT cao hơn valid?", "",
             "> Không có trong kế hoạch đã khoá → **không đổi kết luận** của `oot_report.md`. Chỉ đọc parquet đã có.", "",
             "## Gini theo cửa sổ (CI bootstrap theo hồ sơ, 500 lần)", "",
             "| Cửa sổ | Mô hình | Hồ sơ | Vỡ nợ | Bad rate | Gini (CI) |", "|---|---|---:|---:|---:|---:|"]
    lines += [f"| {r.window} | {r.model} | {r.n:,} | {r.n_bad:,} | {r.bad_rate:.2%} | {r.gini:.3f} ({r.ci_lo:.3f}–{r.ci_hi:.3f}) |"
              for r in win.itertuples()]
    lines += ["", f"Tương quan bad rate tuần ↔ Gini tuần (valid + OOT, tuần ≥ {MIN_BAD} ca vỡ nợ, {len(ok)} tuần): "
              + " · ".join(f"{m} {c:+.2f}" for m, c in corr.items()), "",
              "## Đọc thế nào", "",
              "- Scorecard: Gini valid bị kéo xuống bởi tuần 60–64 (bad rate ~4–5%); từ tuần 65 (bad rate ~2%) đã ngang OOT"
              " → gần hết chênh valid–OOT nằm ở tuần 60–64.",
              "- LightGBM: KHÔNG giải thích được như vậy — valid 65–74 ≈ valid tổng (~0,68), OOT vẫn cao hơn ~0,03"
              " (CI chồng nhau một phần). Phần chênh này để ngỏ.",
              "- Tuần có bad rate thấp thường có Gini cao hơn. Phù hợp với giả thuyết **nhãn chưa chín**: hồ sơ gần đây mới kịp vỡ nợ"
              " những ca vỡ sớm, mà ca vỡ sớm thường dễ xếp hạng hơn. O/E nửa sau thấp hơn nửa đầu (mục 3 báo cáo chính) cùng chiều.",
              "- **Không tách được** khỏi thay đổi thật của tập khách hàng hoặc chính sách duyệt. Gini OOT cao chưa phải bằng chứng"
              " mô hình tốt hơn trong tương lai; cần theo dõi khi nhãn chín (Bước 10)."]
    out = P["rep"] / "oot_posthoc.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _log(P["freeze"], f"khám phá sau lúc {datetime.now():%Y-%m-%d %H:%M:%S}: sha256 {_rel(out)}: {sha256(out)}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
