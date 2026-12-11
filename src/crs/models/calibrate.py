"""Bước 8 — hiệu chỉnh PD, thang 8 hạng rủi ro, cut-off theo lợi nhuận.

Chạy 3 pha (hoặc `make step8`):
  python -m crs.models.calibrate freeze     — khoá configs/calibration_spec.yaml + config.yaml + các file Bước 7 (sha256)
  python -m crs.models.calibrate predict    — kiểm hash, chấm PD thô của scorecard + LightGBM cho tuần 0–74
                                              → data/interim/preds_0_74.parquet. Đây là LẦN ĐỌC VALID DUY NHẤT của Bước 8
  python -m crs.models.calibrate calibrate  — chỉ đọc file parquet: hiệu chỉnh, thang hạng, cut-off, đường lợi nhuận
Phương án chốt sau thảo luận 3 vai + red team (huong_dan_du_an_1.md, PHẦN I).
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.stats import beta

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crs.audit.leakage import apply_placeholder  # noqa: E402
from crs.business.cutoff import (breakeven_pd, logit, pd_at_approval, pd_to_score,  # noqa: E402
                                 profit_curve, profit_grid, review_zone)
from crs.config import ROOT, config_path, load_config, sample_note  # noqa: E402
from crs.evaluate.metrics import gini, oe  # noqa: E402
from crs.models.benchmark import calibration_slope, freeze_files as step7_files, load_model, predict  # noqa: E402
from crs.models.scorecard import sha256  # noqa: E402
from crs.split import load, view  # noqa: E402

SPEC_PATH = ROOT / "configs" / "calibration_spec.yaml"
_PATHS = load_config()["paths"]          # CRS_CONFIG=configs/config_full.yaml → thư mục bản full
REPORTS, MODELS, PREDS = _PATHS["reports"], _PATHS["models"], _PATHS["preds"]
FREEZE = REPORTS / "step8_freeze.txt"


# ---------------------------------------------------------------------------------------------
# Hiệu chỉnh — hàm thuần
# ---------------------------------------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def apply_calibration(p, a: float, b: float, clip: float = 1e-6) -> np.ndarray:
    """PD mới = sigmoid(a + b · logit(PD thô)). b = 1 → chỉ dịch mức; thứ hạng KHÔNG đổi (Gini giữ nguyên)."""
    return sigmoid(a + b * logit(np.clip(np.asarray(p, float), clip, 1 - clip)))


def solve_intercept(p, target: float, b: float = 1.0, clip: float = 1e-6) -> float:
    """Tìm a sao cho PD trung bình sau hiệu chỉnh = target. Phải GIẢI (brentq): 'logit của trung bình'
    không bằng 'trung bình của logit' (bất đẳng thức Jensen) nên lối tắt a = logit(target) − logit(mean p) bị lệch."""
    return brentq(lambda a: apply_calibration(p, a, b, clip).mean() - target, -10, 10, xtol=1e-12)


def choose_method(b: float, rule: dict) -> str:
    """Luật viết sẵn: |b−1| ≤ 0,10 → 'intercept'; trong dải Platt → 'platt'; ngoài → 'stop'."""
    if abs(b - 1) <= rule["intercept_only_if_abs_dev_le"]:
        return "intercept"
    lo, hi = rule["platt_band"]
    return "platt" if lo <= b <= hi else "stop"


# ---------------------------------------------------------------------------------------------
# Thang hạng
# ---------------------------------------------------------------------------------------------
def assign_grade(pd_, edges: list[float]) -> np.ndarray:
    """Hạng 1..len(edges)+1; PD đúng bằng biên rơi vào hạng CAO hơn (rủi ro hơn)."""
    return np.searchsorted(np.asarray(edges), np.asarray(pd_), side="right") + 1


def merge_small_grades(edges: list[float], pd_, min_share: float) -> tuple[list[float], list[str]]:
    """Hạng có < min_share hồ sơ → gộp với hạng kề có ít hồ sơ hơn (bỏ biên giữa hai hạng). Lặp tới khi hết."""
    edges, log = list(edges), []
    while True:
        share = pd.Series(assign_grade(pd_, edges)).value_counts(normalize=True).reindex(range(1, len(edges) + 2), fill_value=0)
        small = share[share < min_share]
        if small.empty or len(edges) == 0:
            return edges, log
        g = int(small.index[0])
        nb = [x for x in (g - 1, g + 1) if 1 <= x <= len(edges) + 1]
        partner = min(nb, key=lambda x: share[x])
        cut = edges[min(g, partner) - 1]
        log.append(f"hạng {g} chỉ {share[g]:.1%} hồ sơ → gộp với hạng {partner} (bỏ biên {cut:.2%})")
        edges.remove(cut)


def jeffreys(bad: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Khoảng tin cậy Jeffreys cho tỷ lệ vỡ nợ: Beta(bad + ½, n − bad + ½)."""
    return float(beta.ppf(alpha / 2, bad + 0.5, n - bad + 0.5)), float(beta.ppf(1 - alpha / 2, bad + 0.5, n - bad + 0.5))


def grade_table(y, pd_, edges) -> pd.DataFrame:
    df = pd.DataFrame({"grade": assign_grade(pd_, edges), "y": np.asarray(y), "pd": np.asarray(pd_)})
    t = df.groupby("grade").agg(n=("y", "size"), bad=("y", "sum"), pd_mean=("pd", "mean"), bad_rate=("y", "mean"))
    t["share"] = t["n"] / t["n"].sum()
    ci = [jeffreys(int(r.bad), int(r.n)) for r in t.itertuples()]
    t["ci_lo"], t["ci_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    t["pd_in_ci"] = (t["pd_mean"] >= t["ci_lo"]) & (t["pd_mean"] <= t["ci_hi"])
    lo = [0.0] + list(edges)
    hi = list(edges) + [1.0]
    t["pd_from"] = [lo[g - 1] for g in t.index]
    t["pd_to"] = [hi[g - 1] for g in t.index]
    return t.reset_index()


def monotone_breaks(t: pd.DataFrame) -> list[str]:
    """Cặp hạng kề nhau mà bad rate hạng sau THẤP hơn hạng trước; ghi rõ CI Jeffreys có chồng nhau không."""
    out = []
    for a, b in zip(t.itertuples(), list(t.itertuples())[1:]):
        if b.bad_rate < a.bad_rate:
            overlap = b.ci_hi >= a.ci_lo
            out.append(f"hạng {a.grade}→{b.grade}: {a.bad_rate:.2%} → {b.bad_rate:.2%} "
                       f"({'CI chồng nhau → chỉ ghi chú' if overlap else 'CI KHÔNG chồng → phải gộp'})")
    return out


def reliability(y, p, n_bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = d.groupby("bin", observed=True).agg(n=("y", "size"), pd_mean=("p", "mean"), bad_rate=("y", "mean"))
    t["oe"] = t["bad_rate"] / t["pd_mean"]
    return t.reset_index()


# ---------------------------------------------------------------------------------------------
# Pha 1: freeze  ·  Pha 2: predict (đọc valid)  ·  Pha 3: calibrate (chỉ đọc parquet)
# ---------------------------------------------------------------------------------------------
def frozen_files() -> list[Path]:
    return [SPEC_PATH, config_path().resolve(), REPORTS / "benchmark_freeze.txt"] + step7_files()


def freeze() -> str:
    hashes = [f"sha256 {p.relative_to(ROOT)}: {sha256(p)}" for p in frozen_files()]
    if FREEZE.exists() and all(h in FREEZE.read_text(encoding="utf-8") for h in hashes):
        # Chạy lại với đúng các file đã khoá → GIỮ thời điểm khoá gốc, chỉ ghi thêm 1 dòng xác nhận
        with FREEZE.open("a", encoding="utf-8") as fh:
            fh.write(f"Chạy lại lúc {datetime.now():%Y-%m-%d %H:%M:%S}: hash khớp bản khoá gốc\n")
    else:
        note = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")).get("version_note", "v1, lần #12")
        lines = [f"Bước 8 khoá lúc {datetime.now():%Y-%m-%d %H:%M:%S} — trước khi đọc valid ({note})"] + hashes
        FREEZE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return FREEZE.read_text(encoding="utf-8")


def check(paths: list[Path]) -> None:
    text = FREEZE.read_text(encoding="utf-8")
    bad = [str(p.relative_to(ROOT)) for p in paths if f"{p.relative_to(ROOT)}: {sha256(p)}" not in text]
    if bad:
        raise SystemExit(f"File đã thay đổi sau khi khoá Bước 8: {bad}")


def predict_phase(cfg: dict) -> Path:
    check(frozen_files())
    if PREDS.exists() and os.environ.get("FORCE") != "1":
        raise SystemExit(f"{PREDS.name} đã có — mỗi lần tạo lại là một lần đọc valid. Dùng FORCE=1 và ghi valid_usage_log.")
    meta = json.loads((MODELS / "benchmark_meta.json").read_text(encoding="utf-8"))
    audit = pd.read_csv(REPORTS / "feature_audit.csv")
    ph = audit.loc[audit["placeholder_to_nan"], "feature"].tolist()
    with (MODELS / "scorecard.pkl").open("rb") as fh:
        card = pickle.load(fh)
    sc_feats = list(card.binning_process_.variable_names)
    cols = sorted(set(meta["lgbm"]["features"]) | {"credamount_770A"})
    lgbm = load_model("lgbm")
    parts = []
    for split in ("train", "valid"):
        d = apply_placeholder(load(cfg, split, columns=cols), ph)
        parts.append(pd.DataFrame({
            "case_id": d["case_id"], "WEEK_NUM": d["WEEK_NUM"], "date_decision": d["date_decision"], "split": split,
            "target": d["target"].astype(int), "ead": d["credamount_770A"],
            "p_scorecard": card.predict_proba(d[sc_feats])[:, 1], "score_scorecard": card.score(d[sc_feats]),
            "p_lgbm": predict("lgbm", lgbm, view(d, meta["lgbm"]["features"]), meta["lgbm"]["categorical"])}))
        del d
        gc.collect()
    out = pd.concat(parts, ignore_index=True)
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PREDS, index=False)
    with FREEZE.open("a", encoding="utf-8") as fh:
        fh.write(f"sha256 {PREDS.relative_to(ROOT)}: {sha256(PREDS)}  (tạo lúc {datetime.now():%Y-%m-%d %H:%M:%S})\n")
    return PREDS


def calibrate_phase(cfg: dict) -> dict:
    check(frozen_files() + [PREDS])
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    eco, sc = cfg["economics"], cfg["scorecard"]
    df = pd.read_parquet(PREDS)
    w0, w1 = spec["anchor"]["weeks"]
    anchor_mask = df["WEEK_NUM"].between(w0, w1)
    anchor = float(df.loc[anchor_mask, "target"].mean())
    va = df[df["split"] == "valid"].reset_index(drop=True)
    y_va = va["target"].to_numpy()
    n_boot, rng = cfg["evaluation"]["bootstrap_iters"], np.random.default_rng(cfg["seed"])

    cal = {}
    for m in spec["models"]:
        p_raw = va[f"p_{m}"].to_numpy()
        b = calibration_slope(y_va, p_raw)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y_va), len(y_va))
            boots.append(calibration_slope(y_va[i], p_raw[i]))
        method = choose_method(b, spec["slope_rule"])
        if method == "stop":
            raise SystemExit(f"{m}: slope {b:.2f} ngoài dải {spec['slope_rule']['platt_band']} — dừng, ghi decision log")
        b_used = 1.0 if method == "intercept" else b
        a = solve_intercept(df.loc[anchor_mask, f"p_{m}"], anchor, b_used, spec["clip"])
        df[f"pd_{m}"] = apply_calibration(df[f"p_{m}"], a, b_used, spec["clip"])
        cal[m] = {"method": method, "a": a, "b": b_used, "slope_valid": b,
                  "slope_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  "anchor": anchor, "anchor_n": int(anchor_mask.sum()), "anchor_bad": int(df.loc[anchor_mask, "target"].sum())}
    va = df[df["split"] == "valid"].reset_index(drop=True)
    tr = df[df["split"] == "train"].reset_index(drop=True)

    # ---- thang hạng (chung), kiểm tỷ trọng trên PD valid của scorecard (chỉ X)
    if cfg.get("full_run", {}).get("merge_small_grades", True):
        edges, merge_log = merge_small_grades(spec["master_scale_edges"], va["pd_scorecard"], spec["grade_share"]["min"])
    else:       # Bước 8b (#28): mốc thang hạng đã khoá từ bản dev → không gộp lại, chỉ báo cáo tỷ trọng
        edges, merge_log = list(spec["master_scale_edges"]), []
    grades = {(m, s): grade_table(d["target"], d[f"pd_{m}"], edges) for m in spec["models"] for s, d in (("train", tr), ("valid", va))}
    big = spec["grade_share"]["max"]
    too_big = {m: grades[(m, "valid")].loc[lambda t: t["share"] > big, "grade"].tolist() for m in spec["models"]}

    # ---- cut-off theo lợi nhuận (scorecard quyết định)
    pd_star = breakeven_pd(eco["base_margin"], eco["base_lgd"])
    factor = sc["pdo"] / np.log(2)
    offset = sc["base_score"] - factor * np.log(sc["base_odds"])
    c = cal["scorecard"]
    p_raw_star = float(apply_calibration([pd_star], -c["a"] / c["b"], 1 / c["b"])[0])   # đảo hiệu chỉnh: PD* → PD thô
    score_cut = float(pd_to_score(p_raw_star, offset, factor))
    # MỘT luật quyết định duy nhất: điểm (đã làm tròn theo bin) ≥ điểm cut. Điểm làm tròn lệch PD vài điểm, nên
    # "PD < PD*" và "điểm ≥ cut" khác nhau ở vài chục hồ sơ (rà soát R.3.5) → mọi số duyệt/từ chối tính theo điểm.
    approved = (va["score_scorecard"] >= score_cut).to_numpy()
    rate = float(approved.mean())
    zone = review_zone(va["pd_scorecard"], pd_star, spec["review_zone_pp"])
    in_zone = va["pd_scorecard"].between(*zone, inclusive="left")
    lgbm_pd = pd_at_approval(va["pd_lgbm"], rate)
    curve = profit_curve(y_va, va["pd_scorecard"], va["ead"].fillna(va["ead"].median()), eco["base_margin"], eco["base_lgd"],
                         spec["approval_step"])
    grid = profit_grid(y_va, va["pd_scorecard"], va["ead"].fillna(va["ead"].median()), eco["margin_grid"], eco["lgd_grid"])
    stress = va["pd_scorecard"] * spec["report_only"]["stress_factor"]
    ead = va["ead"].fillna(va["ead"].median())
    exp_profit = ((1 - va["pd_scorecard"]) * eco["base_margin"] - va["pd_scorecard"] * eco["base_lgd"])[approved].dot(ead[approved])
    exp_profit_stress = ((1 - stress) * eco["base_margin"] - stress * eco["base_lgd"])[approved].dot(ead[approved])

    cutoff = {"pd_star": pd_star, "approval_valid": rate, "rule": "score_scorecard >= scorecard_score",
              "disagree_pd_vs_score": int(((va["pd_scorecard"] < pd_star).to_numpy() != approved).sum()), "scorecard_score": score_cut, "lgbm_pd": lgbm_pd,
              "review_zone_pd": list(zone), "review_zone_share": float(in_zone.mean()),
              "review_zone_n": int(in_zone.sum()), "review_zone_bad": int(va.loc[in_zone, "target"].sum()),
              "approved_bad_rate": float(y_va[approved].mean()), "rejected_bad_rate": float(y_va[~approved].mean()),
              "expected_profit_per_ead": float(exp_profit / ead.sum()),
              "expected_profit_stress_per_ead": float(exp_profit_stress / ead.sum()),
              "realised_profit_per_ead": float(np.where(y_va[approved] == 1, -eco["base_lgd"], eco["base_margin"]).dot(ead[approved]) / ead.sum())}
    out = {"calibration": cal, "master_scale_edges": edges, "merge_log": merge_log, "cutoff": cutoff,
           "economics": {"base_margin": eco["base_margin"], "base_lgd": eco["base_lgd"]}}
    (MODELS / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    with FREEZE.open("a", encoding="utf-8") as fh:
        fh.write(f"sha256 {(MODELS / 'calibration.json').relative_to(ROOT)}: {sha256(MODELS / 'calibration.json')}  (tạo lúc {datetime.now():%Y-%m-%d %H:%M:%S})\n")

    reports = Path(cfg["paths"]["reports"])
    pd.concat([g.assign(model=m, split=s) for (m, s), g in grades.items()]).to_csv(reports / "master_scale.csv", index=False)
    curve.to_csv(reports / "cutoff_curve.csv", index=False)
    grid.to_csv(reports / "profit_grid.csv", index=False)
    rel = {(m, k): reliability(y_va, va[col]) for m in spec["models"] for k, col in (("thô", f"p_{m}"), ("hiệu chỉnh", f"pd_{m}"))}
    plot_reliability(rel, reports / "figures" / "08_reliability.png")
    plot_profit(curve, pd_star, rate, reports / "figures" / "08_profit_curve.png")
    best = curve["profit_realised"].max()
    near = curve.loc[curve["profit_realised"] >= best - 0.02 * abs(best), "approval"]
    return {**out, "flat": (float(near.min()), float(near.max())), "grades": grades, "too_big": too_big, "curve": curve, "grid": grid, "rel": rel, "va": va, "spec": spec,
            "gini": {m: (gini(y_va, va[f"p_{m}"]), gini(y_va, va[f"pd_{m}"])) for m in spec["models"]},
            "oe": {m: (oe(y_va, va[f"p_{m}"]), oe(y_va, va[f"pd_{m}"]), oe(tr["target"], tr[f"pd_{m}"])) for m in spec["models"]}}


def plot_reliability(rel: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, m in zip(axes, ("scorecard", "lgbm")):
        for k, mk in (("thô", "o"), ("hiệu chỉnh", "s")):
            t = rel[(m, k)]
            ax.plot(t["pd_mean"], t["bad_rate"], marker=mk, label=f"PD {k}")
        lim = [0.001, 0.3]
        ax.plot(lim, lim, "k--", lw=1, label="đúng tuyệt đối")
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=f"{m} — valid, 10 nhóm PD",
               xlabel="PD dự báo trung bình", ylabel="Tỷ lệ vỡ nợ thực tế")
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_profit(curve: pd.DataFrame, pd_star: float, rate: float, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(curve["approval"], curve["bad_rate_marginal"], label="Bad rate biên (nhóm 1% vừa thêm)", alpha=0.6)
    ax1.plot(curve["approval"], curve["pd_marginal"], label="PD biên (dự báo)")
    ax1.plot(curve["approval"], curve["bad_rate_cum"], label="Bad rate cộng dồn")
    ax1.axhline(pd_star, color="k", ls="--", lw=1, label=f"PD hoà vốn {pd_star:.1%}")
    ax1.axvline(rate, color="r", ls=":", lw=1, label=f"Cut-off: duyệt {rate:.1%}")
    ax1.set(xlabel="Tỷ lệ duyệt (hồ sơ PD thấp nhất trước)", ylabel="Tỷ lệ", ylim=(0, 0.35))
    ax2 = ax1.twinx()
    ax2.plot(curve["approval"], curve["profit_expected"] / curve["profit_expected"].abs().max(), color="g", lw=2,
             label="Lợi nhuận kỳ vọng (chuẩn hoá)")
    ax2.set_ylabel("Lợi nhuận kỳ vọng (tương đối)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(cfg: dict, res: dict) -> Path:
    cal, cut, eco = res["calibration"], res["cutoff"], res["economics"]
    lines = ["# Bước 8 — Hiệu chỉnh PD, thang hạng, cut-off", "",
             f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. {sample_note(cfg)}. "
             + FREEZE.read_text(encoding="utf-8").splitlines()[0] + ".", "",
             "## 1. Hiệu chỉnh (hình dạng đo trên valid, mức neo bình quân tuần 0–74)", "",
             "| Mô hình | Slope valid (CI 95%) | Cách hiệu chỉnh | a | b | Mức neo | Gini trước → sau | O/E valid trước → sau | O/E train sau |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for m, c in cal.items():
        g, o = res["gini"][m], res["oe"][m]
        lines.append(f"| {m} | {c['slope_valid']:.2f} ({c['slope_ci'][0]:.2f}–{c['slope_ci'][1]:.2f}) | {c['method']} | "
                     f"{c['a']:+.3f} | {c['b']:.2f} | {c['anchor']:.2%} ({c['anchor_bad']:,}/{c['anchor_n']:,}) | "
                     f"{g[0]:.3f} → {g[1]:.3f} | {o[0]:.2f} → {o[1]:.2f} | {o[2]:.2f} |")
    anchor, dr_va = next(iter(cal.values()))["anchor"], float(res["va"]["target"].mean())
    lines += ["", f"Hình: `reports/figures/08_reliability.png`. O/E valid sau hiệu chỉnh KHÔNG phải bằng chứng PD đúng: mức đã được neo "
              f"vào {anchor:.2%} (tuần 0–74, trong đó valid chiếm ~{res['va'].shape[0] / next(iter(cal.values()))['anchor_n']:.0%} số hồ sơ) "
              f"trong khi valid vỡ nợ {dr_va:.2%} (nếu mô hình không 'thấy' valid rủi ro hơn thì O/E ≈ {dr_va / anchor:.2f}).", "",
              "## 2. Thang 8 hạng (dùng chung 2 mô hình) — valid", ""]
    if res["merge_log"]:
        lines += ["Gộp hạng: " + "; ".join(res["merge_log"]), ""]
    for m in cal:
        t = res["grades"][(m, "valid")]
        lines += [f"**{m}**", "", "| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |",
                  "|---:|---|---:|---:|---:|---:|:---:|"]
        lines += [f"| {r.grade} | {r.pd_from:.1%}–{r.pd_to:.1%} | {r.share:.1%} | {r.bad} | {r.pd_mean:.2%} | "
                  f"{r.bad_rate:.2%} ({r.ci_lo:.2%}–{r.ci_hi:.2%}) | {'✅' if r.pd_in_ci else '—'} |" for r in t.itertuples()]
        breaks = monotone_breaks(t)
        out_ci = t.loc[~t["pd_in_ci"], "grade"].tolist()
        lines += ["", f"Thứ tự: {'; '.join(breaks) if breaks else 'bad rate tăng dần qua các hạng (đúng thứ tự)'}. "
                  f"Hạng > 30% hồ sơ: {res['too_big'][m] or 'không có'}. "
                  f"**Mức theo hạng: {len(out_ci)}/{len(t)} hạng có PD ngoài CI Jeffreys** ({out_ci or 'không có'}). "
                  "Slope (một con số) không phát hiện được lệch theo đường cong; không hiệu chỉnh lại trên valid "
                  "(sẽ là chọn theo valid) — công khai, kiểm lại từng hạng trên OOT (chỉ báo cáo).", ""]
    lines += ["## 3. Cut-off theo lợi nhuận (scorecard quyết định)", "",
              f"- Giả định: margin {eco['base_margin']}, LGD {eco['base_lgd']} → **PD hoà vốn {cut['pd_star']:.1%}**",
              f"- **Luật duy nhất: duyệt nếu điểm scorecard ≥ {cut['scorecard_score']:.1f}** (tương ứng PD < {cut['pd_star']:.1%}; "
              f"điểm làm tròn theo bin nên {cut['disagree_pd_vs_score']} hồ sơ valid được quyết định khác nếu dùng PD) → tỷ lệ duyệt valid "
              f"**{cut['approval_valid']:.1%}** (đầu ra, không chọn). Dữ liệu chỉ gồm khoản ĐÃ được duyệt, nên đây không phải "
              "tỷ lệ duyệt trên hồ sơ nộp vào.",
              f"- Bad rate nhóm duyệt {cut['approved_bad_rate']:.2%} · nhóm từ chối {cut['rejected_bad_rate']:.2%}",
              f"- Vùng thẩm định thủ công (±{res['spec']['review_zone_pp']} điểm tỷ lệ duyệt): PD {cut['review_zone_pd'][0]:.1%}–"
              f"{cut['review_zone_pd'][1]:.1%}, {cut['review_zone_share']:.1%} hồ sơ ({cut['review_zone_n']:,} hồ sơ, "
              f"{cut['review_zone_bad']} vỡ nợ)",
              f"- Challenger LightGBM ở **cùng tỷ lệ duyệt**: PD < {cut['lgbm_pd']:.1%}",
              f"- Lợi nhuận kỳ vọng / tổng dư nợ: {cut['expected_profit_per_ead']:+.3f}; kịch bản PD × 1,44: "
              f"{cut['expected_profit_stress_per_ead']:+.3f}; thực tế trên valid: {cut['realised_profit_per_ead']:+.3f} "
              "(mọi con số lợi nhuận dựa trên margin/LGD GIẢ ĐỊNH)",
              f"- Lợi nhuận thực tế (nhãn valid) nằm trong 2% của mức cao nhất khi tỷ lệ duyệt từ {res['flat'][0]:.0%} đến "
              f"{res['flat'][1]:.0%} → cut-off nên hiểu là **một khoảng chính sách**, không phải 'điểm tối ưu' (không chỉnh theo valid).", "",
              "Hình: `reports/figures/08_profit_curve.png`. Bảng đầy đủ: `cutoff_curve.csv`.", "",
              "### Độ nhạy margin × LGD (tỷ lệ duyệt tại PD hoà vốn)", "",
              "| margin \\ LGD | " + " | ".join(f"{l:.2f}" for l in sorted(res["grid"]["lgd"].unique())) + " |",
              "|---|" + "---:|" * res["grid"]["lgd"].nunique()]
    g = res["grid"].pivot(index="margin", columns="lgd", values="approval")
    lines += [f"| {mg:.2f} | " + " | ".join(f"{v:.0%}" for v in row) + " |" for mg, row in g.iterrows()]
    path = Path(cfg["paths"]["reports"]) / "calibration_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = load_config()
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    if phase == "freeze":
        print(freeze())
    elif phase == "predict":
        print(predict_phase(cfg))
    elif phase == "calibrate":
        print(write_report(cfg, calibrate_phase(cfg)).read_text(encoding="utf-8"))
    else:
        raise SystemExit("dùng: python -m crs.models.calibrate [freeze|predict|calibrate]")


if __name__ == "__main__":
    main()
