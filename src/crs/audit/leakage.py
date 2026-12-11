"""Bước 5 — Pha B: kiểm tra có dùng nhãn train (và X của valid), sau khi Pha A đã đóng băng.

Chạy:  python -m crs.audit.leakage        (hoặc `make audit`; cần chạy Pha A trước)
B1  AUC đơn biến trên train — |AUC − 0,5| > 0,25 → đánh dấu, soi tay (AUC cao một mình không phải lý do loại)
B2  Adversarial validation TRONG train (tuần 0–14 vs 45–59) — top 20 để soi, chỉ loại khi có lý do quy trình
B3  Ablation biến địa lý: giữ / bỏ / frequency encoding, fold tuần 0–44 → 45–59, paired bootstrap
B4  Smoke sau audit (CHỈ BÁO CÁO, không quay lại sửa quy tắc) — bỏ qua với `--no-valid` (bản v2: không đọc thêm valid)
Trước khi chạy: kiểm hash của quy tắc + kết quả Pha A khớp audit_freeze.txt (sai → dừng). Sau khi chạy: ghi hash
manual_review.yaml (quyết định soi tay sau khi nhìn nhãn) vào audit_freeze.txt.
Đầu ra: reports/feature_audit.csv, reports/geo_ablation.csv, reports/leakage_report.md
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from crs.audit.rules import RULES_PATH, sha256
from crs.config import ROOT, load_config, sample_note, set_seed
from crs.evaluate.metrics import bootstrap_ci, gini, paired_diff_ci
from crs.features.build import META
from crs.split import load

FLAG_AUC_DIST = 0.25          # |AUC − 0,5| > 0,25 ⇔ AUC > 0,75 hoặc < 0,25
GEO_MAX_LOSS = 0.01           # chọn phương án đơn giản nhất không thua "giữ" quá 0,01 Gini
SIMPLICITY = ["drop", "freq", "keep"]
MANUAL_PATH = ROOT / "configs" / "manual_review.yaml"


def apply_placeholder(df: pd.DataFrame, cols: list[str], value: str = "a55475b1") -> pd.DataFrame:
    """R6: đổi mã giữ chỗ thành NaN ở các cột Pha A đã chọn."""
    for c in cols:
        if c in df and isinstance(df[c].dtype, pd.CategoricalDtype) and value in df[c].cat.categories:
            df[c] = df[c].cat.remove_categories([value])
    return df


def univariate_auc(train: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """B1. Số: AUC trên các dòng có dữ liệu. Chữ: tỷ lệ vỡ nợ học ở tuần 0–29, AUC đo ở tuần 30–59 (không rò rỉ)."""
    early, late = train["WEEK_NUM"] <= 29, train["WEEK_NUM"] >= 30
    rows = []
    for c in feats:
        x, y = train[c], train["target"]
        if isinstance(x.dtype, pd.CategoricalDtype):
            rate = y[early].groupby(x[early], observed=True).mean()
            s = x[late].map(rate).astype(float)
            m = s.notna()
            yy, ss = y[late][m], s[m]
        else:
            m = x.notna()
            yy, ss = y[m], x[m]
        auc = roc_auc_score(yy, ss) if yy.nunique() == 2 and ss.nunique() > 1 else np.nan
        rows.append({"feature": c, "auc_train": auc, "n_auc": int(m.sum())})
    out = pd.DataFrame(rows)
    out["auc_flag"] = (out["auc_train"] - 0.5).abs() > FLAG_AUC_DIST
    return out


def adversarial(train: pd.DataFrame, feats: list[str], seed: int) -> tuple[float, pd.DataFrame]:
    """B2. Phân biệt tuần 0–14 với 45–59 bằng LightGBM. AUC cao + biến top = biến gắn với thời gian/quy trình."""
    a = train[train["WEEK_NUM"] <= 14]
    b = train[train["WEEK_NUM"] >= 45]
    X = pd.concat([a[feats], b[feats]], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(0.8 * len(X))
    tr, te = idx[:cut], idx[cut:]
    m = lgb.LGBMClassifier(random_state=seed, verbose=-1).fit(X.iloc[tr], y[tr])
    auc = roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1])
    imp = pd.DataFrame({"feature": feats, "av_gain": m.booster_.feature_importance("gain")})
    imp["av_rank"] = imp["av_gain"].rank(ascending=False).astype(int)
    return auc, imp


def frequency_encode(fit: pd.Series, *apply: pd.Series) -> list[pd.Series]:
    """Thay nhóm bằng tần suất của nhóm trong dữ liệu fit (chỉ train); nhóm chưa thấy → 0."""
    freq = fit.value_counts(normalize=True)
    return [s.astype(object).map(freq).astype(float).fillna(0.0) for s in apply]


def geo_ablation(train: pd.DataFrame, base: list[str], geo: list[str], seed: int, n_boot: int) -> pd.DataFrame:
    """B3. Fold thời gian TRONG train: học tuần 0–44, chấm tuần 45–59. Cùng một mô hình mặc định cho 3 phương án."""
    fit, test = train[train["WEEK_NUM"] <= 44], train[train["WEEK_NUM"] >= 45]
    preds = {}
    for option in ("keep", "drop", "freq"):
        Xf, Xt = fit[base].copy(), test[base].copy()
        if option == "keep":
            Xf[geo], Xt[geo] = fit[geo], test[geo]
        elif option == "freq":
            for c in geo:
                Xf[c], Xt[c] = frequency_encode(fit[c], fit[c], test[c])
        m = lgb.LGBMClassifier(random_state=seed, verbose=-1).fit(Xf, fit["target"])
        preds[option] = (m.predict_proba(Xf)[:, 1], m.predict_proba(Xt)[:, 1])
    y = test["target"].to_numpy()
    rows = []
    for option, (pf, pt) in preds.items():
        lo, hi = bootstrap_ci(y, pt, n=n_boot)
        d = paired_diff_ci(y, preds["keep"][1], pt, n=n_boot) if option != "keep" else None
        rows.append({"option": option, "gini_fit": gini(fit["target"], pf), "gini_test": gini(y, pt),
                     "ci_lo": lo, "ci_hi": hi, "diff_vs_keep": d["diff"] if d else 0.0,
                     "diff_lo": d["lo"] if d else 0.0, "diff_hi": d["hi"] if d else 0.0})
    out = pd.DataFrame(rows)
    out["gap"] = out["gini_fit"] - out["gini_test"]
    ok = out[out["diff_vs_keep"] >= -GEO_MAX_LOSS]
    choice = next(o for o in SIMPLICITY if o in set(ok["option"]))
    return out.assign(chosen=out["option"] == choice)


def manual_review(feats: list[str], path: Path = MANUAL_PATH) -> tuple[dict[str, str], list[str]]:
    """Soi tay sau B2: {feature: lý do} cần loại (khớp pattern trong configs/manual_review.yaml) + danh sách theo dõi."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    drop = {c: d["reason"] for d in cfg["drop"] for c in feats if d["pattern"] in c}
    return drop, cfg.get("watch", [])


def policy_review(feats: list[str], path: Path = MANUAL_PATH) -> dict[str, str]:
    """Thuộc tính được bảo vệ (mục policy trong manual_review.yaml): loại vì chính sách, không phải vì rò rỉ."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {c: d["reason"] for d in cfg.get("policy", []) for c in feats if d["pattern"] in c}


def policy_cost(train: pd.DataFrame, base: list[str], dropped: list[str], seed: int, n_boot: int) -> dict:
    """B5. Gini mất bao nhiêu khi bỏ thuộc tính được bảo vệ — cùng fold B3 (học tuần 0–44, chấm 45–59), không đọc valid."""
    fit, test = train[train["WEEK_NUM"] <= 44], train[train["WEEK_NUM"] >= 45]
    y = test["target"].to_numpy()
    p = {}
    for name, cols in (("with", base + dropped), ("without", base)):
        m = lgb.LGBMClassifier(random_state=seed, verbose=-1).fit(fit[cols], fit["target"])
        p[name] = m.predict_proba(test[cols])[:, 1]
    d = paired_diff_ci(y, p["with"], p["without"], n=n_boot)
    return {"gini_with": gini(y, p["with"]), "gini_without": gini(y, p["without"]), **d}


def post_audit_smoke(train: pd.DataFrame, valid: pd.DataFrame, feats: list[str], seed: int, n_boot: int) -> dict:
    """B4. Chỉ báo cáo: cùng LightGBM mặc định như smoke Bước 4, nhưng trên bộ biến sau audit."""
    m = lgb.LGBMClassifier(random_state=seed, verbose=-1).fit(train[feats], train["target"])
    pt, pv = m.predict_proba(train[feats])[:, 1], m.predict_proba(valid[feats])[:, 1]
    lo, hi = bootstrap_ci(valid["target"], pv, n=n_boot)
    return {"gini_train": gini(train["target"], pt), "gini_valid": gini(valid["target"], pv), "lo": lo, "hi": hi}


def check_phase_a(reports: Path, rules_path: Path = RULES_PATH) -> None:
    """Pha B chỉ được chạy khi quy tắc + kết quả Pha A còn đúng như lúc chốt (hash trong audit_freeze.txt)."""
    text = (reports / "audit_freeze.txt").read_text(encoding="utf-8")
    bad = [p.name for p in (rules_path, reports / "audit_phase_a.csv") if f"sha256 {p.name}: {sha256(p)}" not in text]
    if bad:
        raise SystemExit(f"Pha A đã thay đổi sau khi chốt: {bad} — chạy lại `make audit-a` trước, không chạy Pha B.")


def run(cfg: dict, n_boot: int | None = None, read_valid: bool = True) -> dict:
    set_seed(cfg["seed"])
    n_boot = n_boot or cfg["evaluation"]["bootstrap_iters"]
    reports = Path(cfg["paths"]["reports"])
    check_phase_a(reports)
    a = pd.read_csv(reports / "audit_phase_a.csv")
    placeholder = a.loc[a["placeholder_to_nan"], "feature"].tolist()
    keep_a = a.loc[a["action_a"] == "keep", "feature"].tolist()
    geo = a.loc[a["action_a"] == "geo_candidate", "feature"].tolist()

    train = apply_placeholder(load(cfg, "train", columns=keep_a + geo), placeholder)
    b1 = univariate_auc(train, keep_a + geo)
    av_auc, b2 = adversarial(train, keep_a, cfg["seed"])
    b3 = geo_ablation(train, keep_a, geo, cfg["seed"], n_boot)
    choice = b3.loc[b3["chosen"], "option"].iloc[0]

    manual, watch = manual_review(keep_a)
    keep_m = [c for c in keep_a if c not in manual]
    av_auc_after, _ = adversarial(train, keep_m, cfg["seed"])
    policy = policy_review(keep_m)
    keep_p = [c for c in keep_m if c not in policy]
    b5 = policy_cost(train, keep_p, list(policy), cfg["seed"], n_boot)

    final = keep_p + (geo if choice == "keep" else [])
    b4 = None
    if choice == "freq":
        final = keep_p + geo
    if read_valid:
        valid = apply_placeholder(load(cfg, "valid", columns=keep_a + geo), placeholder)
        if choice == "freq":                      # mã hoá bằng tần suất học trên toàn train
            for c in geo:
                train[c], valid[c] = frequency_encode(train[c], train[c], valid[c])
        b4 = post_audit_smoke(train, valid, final, cfg["seed"], n_boot)

    audit = (a.merge(b1, on="feature", how="left").merge(b2, on="feature", how="left"))
    audit["action"] = np.where(audit["feature"].isin(final), "keep",
                               np.where(audit["action_a"] == "geo_candidate", f"geo_{choice}", audit["action_a"]))
    audit.loc[audit["action"].eq("geo_freq"), "action"] = "keep_freq"
    audit.loc[audit["feature"].isin(manual), "action"] = "manual_drop"
    audit.loc[audit["feature"].isin(policy), "action"] = "policy_drop"
    audit["reason_manual"] = audit["feature"].map({**manual, **policy})
    audit.loc[audit["feature"].isin(watch), "watch_psi"] = True
    audit.to_csv(reports / "feature_audit.csv", index=False)
    b3.to_csv(reports / "geo_ablation.csv", index=False)
    with (reports / "audit_freeze.txt").open("a", encoding="utf-8") as fh:
        fh.write(f"Pha B chạy lúc {datetime.now():%Y-%m-%d %H:%M:%S} với sha256 {MANUAL_PATH.name}: {sha256(MANUAL_PATH)}"
                 f"{'' if read_valid else ' (không đọc valid)'}\n")
    return {"audit": audit, "av_auc": av_auc, "av_auc_after": av_auc_after, "b3": b3, "b4": b4, "b5": b5,
            "choice": choice, "n_final": len(final), "placeholder": placeholder, "manual": manual, "policy": policy,
            "n_boot": n_boot}


def write_report(cfg: dict, res: dict) -> Path:
    a = res["audit"]
    reports = Path(cfg["paths"]["reports"])
    freeze = (reports / "audit_freeze.txt").read_text(encoding="utf-8").strip()
    rule = a["reason_a"].fillna("").str.split(" ").str[0]
    steps = [("Bắt đầu", len(a))]
    left = len(a)
    for r, name in [("R2", "R2 ngày cập nhật/xử lý"), ("R3", "R3 sự kiện sau quyết định"),
                    ("R3b", "R3b cột đi kèm sự kiện sau quyết định"),
                    ("R4", "R4 độ phủ train < 5%"), ("R5", "R5 missing trôi > 30 điểm")]:
        left -= int((rule == r).sum())
        steps.append((name, left))
    left -= int((a["action_a"] == "fraud_rule").sum())
    steps.append(("R7 dấu hiệu gian lận → tầng quy tắc", left))
    left -= len(res["manual"])
    steps.append(("B2 soi tay: đồng hồ lịch + R5 tính cả a55475b1 (manual_review.yaml)", left))
    left -= len(res["policy"])
    steps.append(("Chính sách: bỏ thuộc tính được bảo vệ (giới tính)", left))
    steps.append((f"B3 biến địa lý: {res['choice']}", res["n_final"]))

    flagged = a[a["auc_flag"].fillna(False)][["feature", "auc_train", "n_auc"]]
    top_av = a.dropna(subset=["av_rank"]).sort_values("av_rank").head(20)[["feature", "av_rank", "date_class", "missing_drift"]]
    b3, b4 = res["b3"], res["b4"]
    lines = [
        "# Leakage audit (Bước 5)", "",
        f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. {sample_note(cfg)}. Quy tắc: `configs/leakage_rules.yaml`. "
        f"Bootstrap {res['n_boot']} lần.", "",
        "## Bằng chứng chốt quy tắc trước khi nhìn nhãn", "", "```", freeze, "```", "",
        "## Waterfall số feature", "", "| Sau quy tắc | Số feature |", "|---|---:|",
    ]
    lines += [f"| {s} | {n} |" for s, n in steps]
    lines += ["", f"R6: {len(res['placeholder'])} cột đổi `a55475b1` → NaN: " + ", ".join(f"`{c}`" for c in res["placeholder"]), "",
              f"## B1 — AUC đơn biến > 0,75 (hoặc < 0,25) trên train: {len(flagged)} cột", ""]
    lines += ["| Feature | AUC | n |", "|---|---:|---:|"] + [f"| `{r.feature}` | {r.auc_train:.3f} | {r.n_auc:,} |" for r in flagged.itertuples()] if len(flagged) else ["Không có cột nào."]
    lines += ["", f"## B2 — Adversarial validation trong train (tuần 0–14 vs 45–59): AUC {res['av_auc']:.3f}", "",
              "Top 20 biến giúp phân biệt hai giai đoạn (để soi tay, không tự động loại):", "",
              "| Hạng | Feature | Loại ngày | Missing trôi |", "|---:|---|---|---:|"]
    lines += [f"| {int(r.av_rank)} | `{r.feature}` | {r.date_class if isinstance(r.date_class, str) else ''} | {r.missing_drift:.0%} |"
              for r in top_av.itertuples()]
    lines += ["", f"Soi tay → loại {len(res['manual'])} cột (lý do trong `configs/manual_review.yaml`):", ""]
    lines += [f"- `{c}` — {why}" for c, why in res["manual"].items()]
    lines += ["", f"AUC adversarial sau khi loại: **{res['av_auc_after']:.3f}** (trước: {res['av_auc']:.3f}). "
              "Vẫn gần 1 nghĩa là còn nhiều biến trôi nhẹ cộng dồn — không loại tiếp vì không có lý do quy trình; "
              "xử lý bằng theo dõi PSI/CSI (Bước 10) và đo Gini theo tuần (Bước 8)."]
    lines += ["", "## B3 — Ablation biến địa lý (học tuần 0–44, chấm tuần 45–59)", "",
              "| Phương án | Gini học | Gini chấm (CI 95%) | Khoảng cách | Chênh so với giữ (CI 95%) | Chọn |",
              "|---|---:|---:|---:|---:|:---:|"]
    lines += [f"| {r.option} | {r.gini_fit:.3f} | {r.gini_test:.3f} ({r.ci_lo:.3f}–{r.ci_hi:.3f}) | {r.gap:.3f} | "
              f"{r.diff_vs_keep:+.3f} ({r.diff_lo:+.3f}–{r.diff_hi:+.3f}) | {'✅' if r.chosen else ''} |" for r in b3.itertuples()]
    lines += ["", f"Quy tắc chọn: phương án đơn giản nhất (bỏ > tần suất > giữ) không thua 'giữ' quá {GEO_MAX_LOSS} Gini.", "",
              "## B4 — Smoke sau audit (chỉ báo cáo, không dùng để sửa quy tắc)", ""]
    if b4 is None:
        lines += [f"- {res['n_final']} feature. **Không chạy** (bản v2, `--no-valid`): không đọc thêm valid; "
                  "con số valid của v2 lấy ở Bước 6–8. Kết quả B4 của v1: `reports/v1/leakage_report.md`.", ""]
    else:
        lines += [f"- {res['n_final']} feature · Gini train **{b4['gini_train']:.3f}** · Gini valid **{b4['gini_valid']:.3f}** "
                  f"(CI {b4['lo']:.3f}–{b4['hi']:.3f}) · khoảng cách {b4['gini_train'] - b4['gini_valid']:.3f}",
                  "- So với smoke Bước 4 (648 feature): Gini train 0,894 · valid 0,638 (CI 0,615–0,661) · khoảng cách 0,256", ""]
    lines += [
              "## B5 — Chi phí của việc bỏ thuộc tính được bảo vệ (học tuần 0–44, chấm tuần 45–59; không đọc valid)", "",
              "Bỏ: " + ", ".join(f"`{c}`" for c in res["policy"]) + " — lý do chính sách, không phải rò rỉ.", "",
              f"- Gini có giới tính {res['b5']['gini_with']:.3f} · không có {res['b5']['gini_without']:.3f} · "
              f"chênh {res['b5']['diff']:+.3f} (CI {res['b5']['lo']:+.3f}…{res['b5']['hi']:+.3f})",
              "- Bỏ biến không có nghĩa là hết chênh lệch giữa các nhóm (biến khác có thể thay thế); "
              "tỷ lệ duyệt và bad rate theo giới/tuổi được báo cáo ở Bước 9.", ""]
    path = reports / "leakage_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = load_config()
    res = run(cfg, read_valid="--no-valid" not in sys.argv)
    print(write_report(cfg, res).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
