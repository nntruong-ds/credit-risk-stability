"""Bước 9 — LẦN ĐỌC OOT DUY NHẤT (tuần 75–91, dữ liệu đầy đủ). Kế hoạch: configs/oot_analysis_plan.yaml; cam kết: decision log #31.

Chạy với CRS_CONFIG=configs/config_full.yaml (hoặc `make oot-*`), theo thứ tự:
  python -m crs.oot freeze    — 8b phải "tất cả ĐẠT"; git sạch; ghi sha256 kế hoạch + tiêu chí + mô hình + code + git SHA
  python -m crs.oot parity    — chấm lại VALID bằng đúng hàm chấm OOT, phải trùng preds_0_74 (chỉ X, không nhãn)
  python -m crs.oot score     — S1: chấm OOT KHÔNG có cột nhãn → preds_oot_x.parquet (sửa lỗi cơ học được, mọi lần thử ghi log)
  python -m crs.oot join      — S2: ghép nhãn ĐÚNG 1 lần → preds_oot.parquet. Sau bước này cấm chấm lại OOT
  python -m crs.oot evaluate  — chỉ đọc parquet: đạt / vàng / trượt, champion vs challenger, báo cáo (chạy lại được)
Đây là module DUY NHẤT gọi load(..., "oot", allow_oot=True) (có test kiểm).
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crs.audit.leakage import apply_placeholder  # noqa: E402
from crs.audit.rules import sha256  # noqa: E402
from crs.config import ROOT, config_path, load_config  # noqa: E402
from crs.evaluate.metrics import (bootstrap_ci, by_period, gini, gini_stability, month_of, oe, paired_diff_ci,  # noqa: E402
                                  psi, week_bootstrap_ci, week_paired_diff_ci)
from crs.models.benchmark import calibration_slope, predict  # noqa: E402
from crs.models.calibrate import apply_calibration, assign_grade, grade_table  # noqa: E402
from crs.split import load, view  # noqa: E402

PLAN = ROOT / "configs" / "oot_analysis_plan.yaml"
ACCEPT = ROOT / "configs" / "oot_acceptance.yaml"
CODE = ["src/crs/oot.py", "src/crs/split.py", "src/crs/evaluate/metrics.py", "src/crs/models/calibrate.py",
        "src/crs/models/benchmark.py", "src/crs/models/scorecard.py", "src/crs/business/cutoff.py", "src/crs/audit/leakage.py"]
SEGMENT_COLS = ["credamount_770A", "pers1_mindays_birth_259D", "pers1_first_sex_738L", "prev1_n_rows"]
MODELS = ("scorecard", "lgbm")
NAMES = {"scorecard": "Scorecard (champion)", "lgbm": "LightGBM (challenger)"}
VERDICT_ORDER = {"đạt": 0, "vàng": 1, "trượt": 2}


def paths(cfg: dict) -> dict:
    rep, mod = Path(cfg["paths"]["reports"]), Path(cfg["paths"]["models"])
    interim = Path(cfg["paths"]["preds"]).parent
    return {"rep": rep, "mod": mod, "freeze": rep / "oot_freeze.txt", "step8b": rep / "step8b_freeze.txt",
            "ref": rep / "oot_ref.json", "preds_x": interim / "preds_oot_x.parquet", "preds": interim / "preds_oot.parquet",
            "preds_0_74": Path(cfg["paths"]["preds"])}


def _cfg() -> dict:
    cfg = load_config()
    if cfg.get("dev_sample_mod"):
        raise SystemExit("Bước 9 chạy trên bản full: CRS_CONFIG=configs/config_full.yaml")
    return cfg


def _log(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{line}\n")


def _rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


# ---------------------------------------------------------------------------------------------
# Phán quyết — hàm thuần (test được, số ngưỡng lấy từ oot_ref.json / oot_acceptance.yaml)
# ---------------------------------------------------------------------------------------------
def verdict_gini(g: float, pass_ge: float, fail_lt: float) -> str:
    """Theo GIÁ TRỊ ĐIỂM (yaml: 'gini >= 0.90*ref'). Đúng bằng ngưỡng đạt → đạt; đúng bằng ngưỡng trượt → vàng."""
    if np.isnan(g):
        return "không đánh giá được"
    return "đạt" if g >= pass_ge else ("vàng" if g >= fail_lt else "trượt")


def monthly_downgrade(status: str, monthly: pd.DataFrame, amber_lt: float, min_bad: int = 30) -> tuple[str, list[str]]:
    """Có tháng đủ ≥ min_bad ca vỡ nợ mà Gini < amber_lt → 'đạt' hạ thành 'vàng' (không bao giờ thành 'trượt')."""
    low = monthly[(monthly["n_bad"] >= min_bad) & (monthly["gini"] < amber_lt)]
    months = [str(m) for m in low["month"]]
    return ("vàng" if status == "đạt" and months else status), months


def verdict_slope(b: float, bands: dict) -> str:
    (p0, p1), (a0, a1) = bands["pass"], bands["amber"]
    return "đạt" if p0 <= b <= p1 else ("vàng" if a0 <= b <= a1 else "trượt")


def worst(*verdicts: str) -> str:
    return max(verdicts, key=lambda v: VERDICT_ORDER.get(v, 3))


def recommend_switch(cond: dict[str, bool]) -> bool:
    """Đổi champion chỉ khi ĐỦ CẢ 4 điều kiện C1–C4 (oot_acceptance.yaml: recommend_switch_if_all)."""
    return all(cond[k] for k in ("C1", "C2", "C3", "C4"))


def psi_band(x: float) -> str:
    return "xanh" if x < 0.10 else ("vàng" if x <= 0.25 else "đỏ")


def decile_bins(train_score: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Nhóm theo phân vị 10%…90% của train; biên trùng gộp lại; biên ngoài ±∞."""
    edges = np.unique(np.quantile(train_score, np.arange(0.1, 1.0, 0.1)))
    return np.searchsorted(edges, np.asarray(score), side="left")


# ---------------------------------------------------------------------------------------------
# Chấm điểm — dùng chung cho parity (valid) và S1 (OOT)
# ---------------------------------------------------------------------------------------------
def score_frame(d: pd.DataFrame, card, booster, meta: dict, cal: dict, clip: float) -> pd.DataFrame:
    """PD thô + PD sản xuất + điểm + hạng + quyết định của 2 mô hình. KHÔNG dùng cột nhãn."""
    sc_feats = list(card.binning_process_.variable_names)
    X_sc = view(d, sc_feats)
    out = pd.DataFrame({"case_id": d["case_id"].to_numpy(), "WEEK_NUM": d["WEEK_NUM"].to_numpy(),
                        "date_decision": d["date_decision"].to_numpy()})
    out["p_scorecard"] = card.predict_proba(X_sc)[:, 1]
    out["score_scorecard"] = np.asarray(card.score(X_sc), float)
    out["p_lgbm"] = predict("lgbm", booster, view(d, meta["lgbm"]["features"]), meta["lgbm"]["categorical"])
    edges, cut = cal["master_scale_edges"], cal["cutoff"]
    for m in MODELS:
        c = cal["calibration"][m]
        out[f"pd_{m}"] = apply_calibration(out[f"p_{m}"], c["a"], c["b"], clip)
        out[f"grade_{m}"] = assign_grade(out[f"pd_{m}"], edges)
    out["approve_champ"] = out["score_scorecard"] >= cut["scorecard_score"]
    out["approve_chal"] = out["pd_lgbm"] < cut["lgbm_pd"]
    return out


def _models(cfg: dict) -> tuple:
    p = paths(cfg)
    with (p["mod"] / "scorecard.pkl").open("rb") as fh:
        card = pickle.load(fh)
    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(p["mod"] / "lgbm_0_59.txt"))
    meta = json.loads((p["mod"] / "benchmark_meta.json").read_text(encoding="utf-8"))
    cal = json.loads((p["mod"] / "calibration.json").read_text(encoding="utf-8"))
    clip = yaml.safe_load((ROOT / "configs" / "calibration_spec.yaml").read_text(encoding="utf-8"))["clip"]
    audit = pd.read_csv(p["rep"] / "feature_audit.csv")
    placeholder = audit.loc[audit["placeholder_to_nan"], "feature"].tolist()
    return card, booster, meta, cal, clip, placeholder


def _columns(card, meta: dict) -> list[str]:
    return list(dict.fromkeys(list(meta["lgbm"]["features"]) + list(card.binning_process_.variable_names) + SEGMENT_COLS))


# ---------------------------------------------------------------------------------------------
# Khoá
# ---------------------------------------------------------------------------------------------
def frozen_files(cfg: dict) -> list[Path]:
    p = paths(cfg)
    return [PLAN, ACCEPT, p["ref"], p["step8b"], config_path().resolve(), Path(cfg["paths"]["categorical_map"]),
            p["rep"] / "feature_audit.csv", p["preds_0_74"]] + \
           [p["mod"] / f for f in ("scorecard.pkl", "lgbm_0_59.txt", "benchmark_meta.json", "calibration.json")] + \
           [ROOT / c for c in CODE]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _last_block(text: str) -> dict[str, str]:
    """Các dòng 'sha256 <file>: <hash>' của LẦN KHOÁ GẦN NHẤT."""
    block = text.split("=== KHOÁ")[-1]
    return dict(line[len("sha256 "):].split(": ", 1) for line in block.splitlines() if line.startswith("sha256 "))


def freeze(cfg: dict) -> None:
    p = paths(cfg)
    head = p["step8b"].read_text(encoding="utf-8").splitlines()
    if "tất cả ĐẠT" not in head[0]:
        raise SystemExit("Bước 8b chưa 'tất cả ĐẠT' — không được mở OOT")
    bad = [ln for ln in head[1:] if ln.startswith("sha256 ") and
           sha256(ROOT / ln[7:].split(": ")[0]) != ln.split(": ")[1].strip()]
    if bad:
        raise SystemExit(f"File của 8b đã thay đổi sau khi khoá: {bad}")
    if p["freeze"].exists() and "S2 ghép nhãn" in p["freeze"].read_text(encoding="utf-8"):
        raise SystemExit("Đã ghép nhãn OOT (S2) — không được khoá lại")
    dirty = _git("status", "--porcelain", "--", "src", "configs", "tests", "Makefile", "pyproject.toml", "requirements.txt")
    if dirty:
        raise SystemExit(f"Git chưa sạch — commit code + kế hoạch trước khi khoá:\n{dirty}")
    files = frozen_files(cfg)
    lines = [f"=== KHOÁ lúc {datetime.now():%Y-%m-%d %H:%M:%S} — TRƯỚC khi chấm OOT",
             f"git HEAD {_git('rev-parse', 'HEAD')} (commit {_git('log', '-1', '--format=%cI')})"] + \
            [f"sha256 {_rel(f)}: {sha256(f)}" for f in files]
    _log(p["freeze"], "\n".join(lines))
    print("\n".join(lines))


def check_freeze(cfg: dict, code: bool = True) -> None:
    p = paths(cfg)
    if not p["freeze"].exists():
        raise SystemExit("Chưa khoá: chạy `python -m crs.oot freeze` trước")
    frozen = _last_block(p["freeze"].read_text(encoding="utf-8"))
    files = [f for f in frozen_files(cfg) if code or not _rel(f).startswith("src/")]
    bad = [_rel(f) for f in files if frozen.get(_rel(f)) != sha256(f)]
    if bad:
        raise SystemExit(f"File đã đổi sau khi khoá Bước 9: {bad}")


# ---------------------------------------------------------------------------------------------
# Parity, S1, S2
# ---------------------------------------------------------------------------------------------
def parity(cfg: dict) -> None:
    """Chấm lại valid (chỉ X) bằng score_frame → phải trùng preds_0_74 của Bước 8b."""
    card, booster, meta, cal, clip, placeholder = _models(cfg)
    d = apply_placeholder(load(cfg, "valid", columns=_columns(card, meta), with_target=False), placeholder)
    new = score_frame(d, card, booster, meta, cal, clip)
    old = pd.read_parquet(paths(cfg)["preds_0_74"]).query("split == 'valid'").sort_values("case_id").reset_index(drop=True)
    assert (new["case_id"].to_numpy() == old["case_id"].to_numpy()).all(), "thứ tự hồ sơ khác"
    diff = {c: float(np.abs(new[c].to_numpy() - old[c].to_numpy()).max()) for c in ("p_scorecard", "score_scorecard", "p_lgbm")}
    print(f"Parity trên {len(new):,} hồ sơ valid: chênh lớn nhất {diff}")
    if max(diff.values()) > 1e-9:
        raise SystemExit("Hàm chấm OOT KHÁC cách chấm ở Bước 8b — sửa code trước khi chấm OOT")
    print("Parity ĐẠT")


def score(cfg: dict) -> None:
    """S1 — chấm OOT không có cột nhãn. Đây là nơi duy nhất đọc X của OOT."""
    p = paths(cfg)
    if p["preds"].exists() or (p["freeze"].exists() and "S2 ghép nhãn" in p["freeze"].read_text(encoding="utf-8")):
        raise SystemExit("Đã ghép nhãn OOT (S2) — cấm chấm lại OOT")
    check_freeze(cfg, code=True)
    _log(p["freeze"], f"S1 thử chấm OOT lúc {datetime.now():%Y-%m-%d %H:%M:%S} (không đọc nhãn)")
    card, booster, meta, cal, clip, placeholder = _models(cfg)
    d = apply_placeholder(load(cfg, "oot", columns=_columns(card, meta), allow_oot=True, with_target=False), placeholder)
    assert "target" not in d.columns
    out = score_frame(d, card, booster, meta, cal, clip)
    out["ead"] = d["credamount_770A"].to_numpy()
    out["age_years"] = d["pers1_mindays_birth_259D"].to_numpy() / 365.25
    out["sex"] = d["pers1_first_sex_738L"].astype(str).replace("nan", "thiếu").to_numpy()
    out["is_new"] = d["prev1_n_rows"].isna().to_numpy()
    bins = card.binning_process_.transform(view(d, list(card.binning_process_.variable_names)), metric="bins")
    for c in bins.columns:
        out[f"bin_{c}"] = bins[c].astype(str).to_numpy()
    n_expected = json.loads((p["rep"] / "check_data.json").read_text(encoding="utf-8"))["rows"]["oot_75_91"]
    problems = [m for m, ok in (("số hàng", len(out) == n_expected), ("case_id trùng", out["case_id"].is_unique),
                                ("PD thiếu", out[["p_scorecard", "p_lgbm"]].notna().all().all())) if not ok]
    if problems:
        raise SystemExit(f"S1 lỗi cơ học: {problems} — sửa code, khoá lại, chấm lại (chưa đọc nhãn nên được phép)")
    tmp = p["preds_x"].with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    os.replace(tmp, p["preds_x"])
    _log(p["freeze"], f"S1 xong: sha256 {_rel(p['preds_x'])}: {sha256(p['preds_x'])} ({len(out):,} hồ sơ)")
    print(f"S1 xong: {len(out):,} hồ sơ OOT, tuần {out['WEEK_NUM'].min()}–{out['WEEK_NUM'].max()}. Chưa đọc nhãn.")


def join_labels(cfg: dict) -> None:
    """S2 — ghép nhãn OOT ĐÚNG 1 lần. Sau bước này mọi lần chấm lại OOT bị từ chối."""
    p = paths(cfg)
    text = p["freeze"].read_text(encoding="utf-8") if p["freeze"].exists() else ""
    if p["preds"].exists() or "S2 ghép nhãn" in text:
        raise SystemExit("Đã ghép nhãn OOT rồi — chỉ được 1 lần")
    check_freeze(cfg, code=True)
    s1 = [ln for ln in text.splitlines() if ln.startswith("S1 xong")]
    if not s1 or sha256(p["preds_x"]) not in s1[-1]:
        raise SystemExit("File S1 không khớp hash của lần chấm cuối — chạy lại S1")
    x = pd.read_parquet(p["preds_x"])
    y = load(cfg, "oot", columns=[], allow_oot=True)[["case_id", "target"]]
    out = x.merge(y, on="case_id", how="left", validate="one_to_one")
    if out["target"].isna().any() or len(out) != len(x):
        raise SystemExit("Ghép nhãn lỗi: thiếu nhãn")
    tmp = p["preds"].with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    os.replace(tmp, p["preds"])
    _log(p["freeze"], f"S2 ghép nhãn lúc {datetime.now():%Y-%m-%d %H:%M:%S}: sha256 {_rel(p['preds'])}: {sha256(p['preds'])}")
    print(f"S2 xong: {len(out):,} hồ sơ có nhãn. Từ giờ cấm chấm lại OOT.")


# ---------------------------------------------------------------------------------------------
# Đánh giá — chỉ đọc parquet
# ---------------------------------------------------------------------------------------------
def _ci_fmt(ci) -> str:
    return f"{ci[0]:.3f}–{ci[1]:.3f}"


def model_block(df: pd.DataFrame, m: str, ref: dict, plan: dict, n: int, seed: int) -> dict:
    """Mọi chỉ số ràng buộc của một mô hình trên OOT."""
    y, p, pdp, w = df["target"].to_numpy(), df[f"p_{m}"].to_numpy(), df[f"pd_{m}"].to_numpy(), df["WEEK_NUM"].to_numpy()
    r = ref["models"][m]
    g = gini(y, p)
    v_g = verdict_gini(g, r["pass_if_gini_ge"], r["fail_if_gini_lt"])
    monthly = by_period(df.assign(month=month_of(df)), p, "month")
    v_gm, low_months = monthly_downgrade(v_g, monthly, r["monthly_amber_if_lt"], plan["binding"]["monthly"]["min_bad"])
    b = calibration_slope(y, pdp)
    v_s = verdict_slope(b, plan["binding"]["slope"]["bands"])
    ci, ciw = bootstrap_ci(y, p, n=n, seed=seed), week_bootstrap_ci(y, p, w, n=n, seed=seed)
    near = ci[0] < r["pass_if_gini_ge"] <= ci[1] or ci[0] < r["fail_if_gini_lt"] <= ci[1] or \
        ciw[0] < r["pass_if_gini_ge"] <= ciw[1] or ciw[0] < r["fail_if_gini_lt"] <= ciw[1]
    return {"gini": g, "ci": ci, "ci_week": ciw, "ref": r["ref_gini_valid_full"], "keep_share": g / r["ref_gini_valid_full"],
            "pass_ge": r["pass_if_gini_ge"], "fail_lt": r["fail_if_gini_lt"], "v_gini": v_g, "v_gini_monthly": v_gm,
            "low_months": low_months, "monthly": monthly, "slope": b, "v_slope": v_s, "oe": oe(y, pdp),
            "status": worst(v_gm, v_s), "near_threshold": near,
            "kaggle": gini_stability(by_period(df, p, "WEEK_NUM")), "weekly": by_period(df, p, "WEEK_NUM")}


def swap(df: pd.DataFrame, champ: np.ndarray, chal: np.ndarray, n: int, seed: int) -> dict:
    y = df["target"].to_numpy()
    sin, sout = chal & ~champ, champ & ~chal
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a, b = sin[i], sout[i]
        boots.append(y[i][a].mean() - y[i][b].mean() if a.any() and b.any() else np.nan)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if not np.all(np.isnan(boots)) else (np.nan, np.nan)
    return {"n_in": int(sin.sum()), "bad_in": int(y[sin].sum()), "n_out": int(sout.sum()), "bad_out": int(y[sout].sum()),
            "br_in": float(y[sin].mean()) if sin.any() else np.nan, "br_out": float(y[sout].mean()) if sout.any() else np.nan,
            "delta": float(y[sin].mean() - y[sout].mean()) if sin.any() and sout.any() else np.nan,
            "lo": float(lo), "hi": float(hi)}


def profit(df: pd.DataFrame, approved: np.ndarray, pd_: np.ndarray, ead: np.ndarray, eco: dict) -> dict:
    y, m, lgd = df["target"].to_numpy(), eco["base_margin"], eco["base_lgd"]
    exp = ((1 - pd_) * m - pd_ * lgd)[approved].dot(ead[approved]) / ead.sum()
    stress = np.minimum(pd_ * 1.44, 1)
    exp_s = ((1 - stress) * m - stress * lgd)[approved].dot(ead[approved]) / ead.sum()
    real = np.where(y[approved] == 1, -lgd, m).dot(ead[approved]) / ead.sum()
    return {"expected": float(exp), "stress_x1.44": float(exp_s), "realised": float(real)}


def segments(df: pd.DataFrame, plan: dict) -> pd.DataFrame:
    bands = plan["report_only"]["segments"]["age"]["bands"]
    labels = [f"{a}–{b - 1}" if b < 200 else f"≥ {a}" for a, b in zip(bands[:-1], bands[1:])]
    labels[0] = f"< {bands[1]}"
    age = pd.cut(df["age_years"], bands, right=False, labels=labels)
    fam = {"tuổi": age.cat.add_categories("thiếu").fillna("thiếu"),          # giữ đúng thứ tự nhóm tuổi
           "giới (chỉ giám sát)": df["sex"], "khách": pd.Series(np.where(df["is_new"], "mới", "cũ"), index=df.index)}
    rows = []
    for family, s in fam.items():
        for level, g in df.groupby(s, observed=True, sort=True):
            y = g["target"].to_numpy()
            rows.append({"family": family, "level": level, "n": len(g), "bad": int(y.sum()),
                         "gini_scorecard": gini(y, g["p_scorecard"]) if y.sum() >= 30 else np.nan,
                         "oe_scorecard": oe(y, g["pd_scorecard"]), "approval": g["approve_champ"].mean(),
                         "approved_bad_rate": y[g["approve_champ"].to_numpy()].mean() if g["approve_champ"].any() else np.nan})
    out = pd.DataFrame(rows)
    out["approval_ratio_min_max"] = out.groupby("family")["approval"].transform(lambda a: a.min() / a.max())
    return out


def window_metrics(df: pd.DataFrame, name: str, mask: np.ndarray) -> list[dict]:
    d = df[mask]
    y = d["target"].to_numpy()
    return [{"window": name, "model": m, "n": len(d), "bad": int(y.sum()), "gini": gini(y, d[f"p_{m}"]),
             "oe": oe(y, d[f"pd_{m}"]), "slope": calibration_slope(y, d[f"pd_{m}"].to_numpy())} for m in MODELS]


def maturity(df: pd.DataFrame, n: int, seed: int) -> list[dict]:
    """Chỉ báo cáo: O/E tuần 75–83 vs 84–91, tỷ số + CI bootstrap theo hồ sơ."""
    early, late = df["WEEK_NUM"].between(75, 83).to_numpy(), df["WEEK_NUM"].between(84, 91).to_numpy()
    y = df["target"].to_numpy()
    rng = np.random.default_rng(seed)
    out = []
    for m in MODELS:
        p = df[f"pd_{m}"].to_numpy()
        boots = []
        for _ in range(n):
            k = rng.integers(0, len(y), len(y))
            yy, pp, ee, ll = y[k], p[k], early[k], late[k]
            boots.append((yy[ll].mean() / pp[ll].mean()) / (yy[ee].mean() / pp[ee].mean()))
        e, l_ = oe(y[early], p[early]), oe(y[late], p[late])
        out.append({"model": m, "oe_75_83": e, "oe_84_91": l_, "ratio": l_ / e,
                    "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5))})
    return out


def stability(cfg: dict, df: pd.DataFrame, card) -> tuple[list[dict], pd.DataFrame]:
    """PSI điểm (phân vị train 0–59) + CSI 19 biến scorecard (bin của scorecard). Train chỉ đọc X."""
    tr = pd.read_parquet(paths(cfg)["preds_0_74"]).query("split == 'train'")
    rows = []
    for m, col in (("scorecard", "score_scorecard"), ("lgbm", "p_lgbm")):
        v = psi(decile_bins(tr[col].to_numpy(), tr[col].to_numpy()), decile_bins(tr[col].to_numpy(), df[col].to_numpy()))
        rows.append({"model": m, "psi": v, "band": psi_band(v)})
    feats = list(card.binning_process_.variable_names)
    _, _, _, _, _, placeholder = _models(cfg)
    X = apply_placeholder(load(cfg, "train", columns=feats, with_target=False), placeholder)
    tb = card.binning_process_.transform(view(X, feats), metric="bins")
    csi = pd.DataFrame([{"feature": f, "csi": psi(tb[f].astype(str), df[f"bin_{f}"])} for f in feats]).sort_values("csi", ascending=False)
    csi["band"] = csi["csi"].map(psi_band)
    return rows, csi


def plot_weekly(res: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, m in zip(axes, MODELS):
        w = res[m]["weekly"]
        ok = w["n_bad"] >= 30
        ax.axvspan(76.5, 79.5, color="grey", alpha=0.2, label="tuần 77–79 (mất dữ liệu FPD)")
        ax.plot(w["WEEK_NUM"], w["gini"], "-", color="C0", alpha=0.5)
        ax.plot(w.loc[ok, "WEEK_NUM"], w.loc[ok, "gini"], "o", color="C0", label="Gini tuần (≥ 30 ca vỡ nợ)")
        ax.plot(w.loc[~ok, "WEEK_NUM"], w.loc[~ok, "gini"], "o", mfc="none", color="C0", label="Gini tuần (< 30 ca)")
        ax.axhline(res[m]["pass_ge"], color="green", ls="--", label=f"ngưỡng đạt {res[m]['pass_ge']:.3f}")
        ax.axhline(res[m]["fail_lt"], color="red", ls="--", label=f"ngưỡng trượt {res[m]['fail_lt']:.3f}")
        ax.set(title=f"{NAMES[m]} — OOT", xlabel="Tuần", ylabel="Gini")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(cfg: dict) -> None:
    p = paths(cfg)
    text = p["freeze"].read_text(encoding="utf-8")
    s2 = [ln for ln in text.splitlines() if ln.startswith("S2 ghép nhãn")]
    if not s2 or sha256(p["preds"]) not in s2[-1]:
        raise SystemExit("preds_oot.parquet không khớp hash lúc ghép nhãn")
    check_freeze(cfg, code=False)          # kế hoạch, tiêu chí, mô hình không đổi; code phân tích được sửa (ghi hash)
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    ref = json.loads(p["ref"].read_text(encoding="utf-8"))
    cal = json.loads((p["mod"] / "calibration.json").read_text(encoding="utf-8"))
    n, seed = plan["bootstrap"]["n"], plan["bootstrap"]["seed"]
    df = pd.read_parquet(p["preds"])
    y = df["target"].to_numpy()
    res = {m: model_block(df, m, ref, plan, n, seed) for m in MODELS}

    # ---- champion vs challenger
    d_case = paired_diff_ci(y, df["p_scorecard"], df["p_lgbm"], n=n, seed=seed)
    d_week = week_paired_diff_ci(y, df["p_scorecard"], df["p_lgbm"], df["WEEK_NUM"], n=n, seed=seed)
    sw = swap(df, df["approve_champ"].to_numpy(), df["approve_chal"].to_numpy(), n, seed)
    cond = {"C1": res["lgbm"]["status"] != "trượt", "C2": d_case["lo"] >= 0.02,
            "C3": bool(sw["hi"] < 0), "C4": d_week["lo"] >= 0.02}
    switch = recommend_switch(cond)
    appr = {"scorecard": float(df["approve_champ"].mean()), "lgbm": float(df["approve_chal"].mean())}
    sw_matched = None
    if abs(appr["scorecard"] - appr["lgbm"]) > 0.01:      # chỉ báo cáo: cùng tỷ lệ duyệt OOT
        thr = np.quantile(df["pd_lgbm"], appr["scorecard"])
        sw_matched = swap(df, df["approve_champ"].to_numpy(), (df["pd_lgbm"] < thr).to_numpy(), n, seed)

    # ---- kinh doanh (EAD thiếu → trung vị EAD valid, đã khoá)
    va = pd.read_parquet(p["preds_0_74"]).query("split == 'valid'")
    ead = df["ead"].fillna(va["ead"].median()).to_numpy()
    eco = cfg["economics"]
    biz = {m: {"approval": appr[m], **profit(df, df[a].to_numpy(), df[f"pd_{m}"].to_numpy(), ead, eco),
               "approved_bad_rate": float(y[df[a].to_numpy()].mean()), "rejected_bad_rate": float(y[~df[a].to_numpy()].mean())}
           for m, a in (("scorecard", "approve_champ"), ("lgbm", "approve_chal"))}

    # ---- chỉ báo cáo
    edges = cal["master_scale_edges"]
    grades = pd.concat([grade_table(y, df[f"pd_{m}"], edges).assign(model=m) for m in MODELS])
    w = df["WEEK_NUM"]
    sens = pd.DataFrame(window_metrics(df, "toàn bộ 75–91", np.ones(len(df), bool))
                        + window_metrics(df, "bỏ 4 tuần cuối (75–87)", w.between(75, 87).to_numpy())
                        + window_metrics(df, "bỏ 8 tuần cuối (75–83)", w.between(75, 83).to_numpy())
                        + window_metrics(df, "bỏ tuần 77–79", ~w.between(77, 79).to_numpy()))
    mat = pd.DataFrame(maturity(df, n, seed))
    with (p["mod"] / "scorecard.pkl").open("rb") as fh:
        card = pickle.load(fh)
    psi_rows, csi = stability(cfg, df, card)
    seg = segments(df, plan)

    # ---- ghi file
    rep = p["rep"]
    verdicts = pd.DataFrame([
        {"mô hình": m, "tiêu chí": "Gini (ràng buộc)", "giá trị": res[m]["gini"], "ngưỡng": f"đạt ≥ {res[m]['pass_ge']:.3f}; trượt < {res[m]['fail_lt']:.3f}",
         "kết quả": res[m]["v_gini"]} for m in MODELS] + [
        {"mô hình": m, "tiêu chí": "Gini theo tháng (≥ 30 ca)", "giá trị": ", ".join(res[m]["low_months"]) or "không tháng nào dưới ngưỡng",
         "ngưỡng": f"< {ref['models'][m]['monthly_amber_if_lt']:.3f} → hạ 'đạt' thành 'vàng'", "kết quả": res[m]["v_gini_monthly"]} for m in MODELS] + [
        {"mô hình": m, "tiêu chí": "Slope (ràng buộc)", "giá trị": res[m]["slope"], "ngưỡng": "đạt [0,8; 1,2]; vàng [0,7; 1,3]",
         "kết quả": res[m]["v_slope"]} for m in MODELS] + [
        {"mô hình": m, "tiêu chí": "TỔNG (xấu nhất)", "giá trị": "", "ngưỡng": "", "kết quả": res[m]["status"]} for m in MODELS])
    verdicts.to_csv(rep / "oot_verdicts.csv", index=False)
    pd.concat([res[m]["weekly"].assign(model=m) for m in MODELS]).to_csv(rep / "oot_weekly.csv", index=False)
    pd.concat([res[m]["monthly"].assign(model=m) for m in MODELS]).to_csv(rep / "oot_monthly.csv", index=False)
    grades.to_csv(rep / "oot_grades.csv", index=False)
    sens.to_csv(rep / "oot_sensitivity.csv", index=False)
    seg.to_csv(rep / "oot_segments.csv", index=False)
    csi.to_csv(rep / "oot_csi.csv", index=False)
    plot_weekly(res, rep / "figures" / "09_weekly_gini.png")
    path = write_report(cfg, res, ref, d_case, d_week, sw, sw_matched, cond, switch, appr, biz, grades, sens, mat, psi_rows, csi, seg, text)
    _log(p["freeze"], f"evaluate lúc {datetime.now():%Y-%m-%d %H:%M:%S}: sha256 src/crs/oot.py: {sha256(ROOT / 'src/crs/oot.py')}; "
                      f"sha256 {_rel(path)}: {sha256(path)}")
    print(path.read_text(encoding="utf-8"))


def write_report(cfg, res, ref, d_case, d_week, sw, sw_matched, cond, switch, appr, biz, grades, sens, mat, psi_rows, csi, seg,
                 freeze_text) -> Path:
    s2 = [ln for ln in freeze_text.splitlines() if ln.startswith("S2 ghép nhãn")][-1]
    head = [ln for ln in freeze_text.splitlines() if ln.startswith("=== KHOÁ") or ln.startswith("git HEAD")][-2:]
    icon = {"đạt": "✅ ĐẠT", "vàng": "🟡 VÀNG", "trượt": "❌ TRƯỢT"}
    g_sc = grades[grades["model"] == "scorecard"]
    n_cases, n_bad = int(g_sc["n"].sum()), int(g_sc["bad"].sum())
    L = ["# Bước 9 — Kiểm định ngoài thời gian (OOT): lần đọc duy nhất", "",
         f"Dữ liệu đầy đủ, tuần 75–91: **{n_cases:,} hồ sơ**, **{n_bad:,} ca vỡ nợ**. Tiêu chí: `configs/oot_acceptance.yaml` v2 + "
         "`reports/full/oot_ref.json` + `configs/oot_analysis_plan.yaml`, khoá trước khi chấm (decision log #31).", "",
         "```", *head, s2, "```", "",
         "## 1. Kết luận một cái nhìn", "",
         "| Mô hình | Gini OOT (CI hồ sơ · CI tuần) | Giữ được so với valid | Gini | Theo tháng | Slope | **Tổng** |",
         "|---|---:|---:|:---:|:---:|:---:|:---:|"]
    for m in MODELS:
        r = res[m]
        L.append(f"| {NAMES[m]} | **{r['gini']:.3f}** ({_ci_fmt(r['ci'])} · {_ci_fmt(r['ci_week'])}) | {r['keep_share']:.0%} của {r['ref']:.3f} | "
                 f"{icon.get(r['v_gini'], r['v_gini'])} | {icon.get(r['v_gini_monthly'], '')} | {r['slope']:.2f} {icon.get(r['v_slope'], '')} | "
                 f"**{icon.get(r['status'], r['status'])}** |")
    L += ["", "Phân loại theo giá trị điểm (đúng như yaml viết); CI chỉ để ghi chú."]
    for m in MODELS:
        r = res[m]
        if r["near_threshold"]:
            L.append(f"- {NAMES[m]}: CI chứa một ngưỡng → **sát ngưỡng** (kết luận vẫn theo giá trị điểm).")
    L += ["", "## 2. Champion hay challenger?", "",
          f"- Chênh Gini LightGBM − scorecard: **{d_case['diff']:+.3f}** (CI theo hồ sơ {d_case['lo']:+.3f}…{d_case['hi']:+.3f}; "
          f"CI theo tuần {d_week['lo']:+.3f}…{d_week['hi']:+.3f})",
          f"- Ở cut-off đã khoá: scorecard duyệt {appr['scorecard']:.1%}, LightGBM duyệt {appr['lgbm']:.1%}",
          f"- Swap-set: LightGBM duyệt thêm {sw['n_in']:,} hồ sơ scorecard từ chối (bad rate {sw['br_in']:.2%}); "
          f"từ chối {sw['n_out']:,} hồ sơ scorecard duyệt (bad rate {sw['br_out']:.2%}); chênh {sw['delta']:+.2%} "
          f"(CI {sw['lo']:+.2%}…{sw['hi']:+.2%})", "",
          "| Điều kiện (đủ cả 4 mới khuyến nghị đổi) | Đạt? |", "|---|:---:|",
          f"| C1 LightGBM không 'trượt' | {'✅' if cond['C1'] else '❌'} |",
          f"| C2 cận dưới CI theo hồ sơ của chênh Gini ≥ 0,02 ({d_case['lo']:+.3f}) | {'✅' if cond['C2'] else '❌'} |",
          f"| C3 cận trên CI chênh bad rate swap < 0 ({sw['hi']:+.2%}) | {'✅' if cond['C3'] else '❌'} |",
          f"| C4 cận dưới CI theo tuần của chênh Gini ≥ 0,02 ({d_week['lo']:+.3f}) | {'✅' if cond['C4'] else '❌'} |", "",
          f"**{'Khuyến nghị đổi sang LightGBM — chỉ là khuyến nghị, kèm chi phí giải thích (19 biến → 300 biến, lý do từ chối theo nhóm).' if switch else 'Giữ champion (scorecard): chưa đủ bằng chứng để đổi.'}**"]
    if sw_matched:
        L += ["", f"Chỉ báo cáo — swap ở CÙNG tỷ lệ duyệt OOT: chênh bad rate {sw_matched['delta']:+.2%} "
                  f"(CI {sw_matched['lo']:+.2%}…{sw_matched['hi']:+.2%}; {sw_matched['n_in']:,} vào / {sw_matched['n_out']:,} ra)."]
    L += ["", "## 3. Mức PD (O/E) và độ chín của nhãn — chỉ báo cáo", "",
          "| Mô hình | O/E OOT (PD sản xuất) | O/E tuần 75–83 | O/E tuần 84–91 | Tỷ số cuối/đầu (CI) |", "|---|---:|---:|---:|---:|"]
    for r in mat.itertuples():
        L.append(f"| {NAMES[r.model]} | {res[r.model]['oe']:.2f} | {r.oe_75_83:.2f} | {r.oe_84_91:.2f} | {r.ratio:.2f} ({r.ci_lo:.2f}–{r.ci_hi:.2f}) |")
    L += ["", "Tỷ lệ vỡ nợ OOT tổng đã biết từ Bước 2 (dự kiến O/E ≈ 0,62) → O/E không nói gì về chất lượng mô hình. "
              "Kế hoạch: **không hiệu chỉnh lại trên OOT**; nếu O/E ngoài [0,8; 1,2] thì chỉ khuyến nghị hiệu chỉnh intercept cho chu kỳ sau. "
              "Nếu O/E nửa sau thấp hơn nửa đầu: phù hợp với giả thuyết nhãn chưa chín; không tách được khỏi thay đổi thật của rủi ro.", "",
          "## 4. Kinh doanh ở cut-off đã khoá (margin, LGD là GIẢ ĐỊNH)", "",
          "| Mô hình | Tỷ lệ duyệt | Bad rate duyệt | Bad rate từ chối | Lợi nhuận kỳ vọng / EAD | PD × 1,44 | Thực tế |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        b = biz[m]
        L.append(f"| {NAMES[m]} | {b['approval']:.1%} | {b['approved_bad_rate']:.2%} | {b['rejected_bad_rate']:.2%} | "
                 f"{b['expected']:+.3f} | {b['stress_x1.44']:+.3f} | {b['realised']:+.3f} |")
    L += ["", "Lợi nhuận thực tế cao hơn hay thấp hơn kỳ vọng chủ yếu do tỷ lệ vỡ nợ OOT, không phải do mô hình.", "",
          "## 5. Thang hạng (PD sản xuất, mốc đã khoá) — chỉ báo cáo", ""]
    for m in MODELS:
        g = grades[grades["model"] == m]
        L += [f"**{NAMES[m]}** — {int((~g['pd_in_ci']).sum())}/{len(g)} hạng có PD ngoài CI Jeffreys", "",
              "| Hạng | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI) |", "|---:|---:|---:|---:|---:|"]
        L += [f"| {r.grade} | {r.share:.1%} | {r.bad} | {r.pd_mean:.2%} | {r.bad_rate:.2%} ({r.ci_lo:.2%}–{r.ci_hi:.2%}) |" for r in g.itertuples()]
        L.append("")
    L += ["## 6. Theo thời gian — chỉ báo cáo", "",
          f"Metric ổn định Kaggle (17 tuần): scorecard {res['scorecard']['kaggle']:.3f} · LightGBM {res['lgbm']['kaggle']:.3f}. "
          "Hình: `reports/full/figures/09_weekly_gini.png` (vùng xám = tuần 77–79 mất dữ liệu FPD).", "",
          "| Tháng | Vỡ nợ | Gini scorecard | Gini LightGBM |", "|---|---:|---:|---:|"]
    ms, ml = res["scorecard"]["monthly"].set_index("month"), res["lgbm"]["monthly"].set_index("month")
    L += [f"| {mo}{' ⚠️ < 30 ca' if ms.loc[mo, 'n_bad'] < 30 else ''} | {ms.loc[mo, 'n_bad']} | {ms.loc[mo, 'gini']:.3f} | {ml.loc[mo, 'gini']:.3f} |"
          for mo in ms.index]
    L += ["", "**Độ nhạy theo cửa sổ (chỉ báo cáo)**", "", "| Cửa sổ | Mô hình | n | Vỡ nợ | Gini | O/E | Slope |", "|---|---|---:|---:|---:|---:|---:|"]
    L += [f"| {r.window} | {r.model} | {r.n:,} | {r.bad:,} | {r.gini:.3f} | {r.oe:.2f} | {r.slope:.2f} |" for r in sens.itertuples()]
    L += ["", "## 7. Ổn định phân bố (PSI điểm so với train 0–59; CSI 19 biến scorecard)", ""]
    L += [f"- PSI {NAMES[r['model']]}: **{r['psi']:.3f}** ({r['band']})" for r in psi_rows]
    L += ["", "CSI cao nhất: " + "; ".join(f"`{r.feature}` {r.csi:.3f} ({r.band})" for r in csi.head(5).itertuples()), "",
          "## 8. Theo nhóm khách — chỉ báo cáo, không phải tuyên bố công bằng", "",
          "| Nhóm | Mức | Hồ sơ | Vỡ nợ | Gini scorecard | O/E | Tỷ lệ duyệt | Bad rate nhóm duyệt |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {r.family} | {r.level} | {r.n:,} | {r.bad:,} | {'—' if np.isnan(r.gini_scorecard) else f'{r.gini_scorecard:.3f}'} | "
          f"{r.oe_scorecard:.2f} | {r.approval:.1%} | {r.approved_bad_rate:.2%} |" for r in seg.itertuples()]
    flag = seg.drop_duplicates("family").query("approval_ratio_min_max < 0.8")
    L += ["", "Tỷ số tỷ lệ duyệt nhỏ nhất/lớn nhất < 0,80 (chỉ mô tả): " + (", ".join(flag["family"]) if len(flag) else "không nhóm nào") + ".", "",
          "Giới tính bị loại khỏi mô hình vì chính sách; ở đây chỉ dùng để giám sát. Chênh lệch giữa nhóm có thể do biến khác thay thế.", "",
          "## 9. Điều cấm sau khi ghép nhãn (đã tuân thủ)", "",
          "Không chấm lại OOT; không chỉnh mô hình, ngưỡng, cut-off, mốc hạng; không hiệu chỉnh lại PD trên OOT. "
          "Mọi phân tích ngoài kế hoạch được gắn nhãn 'khám phá sau'.", ""]
    path = paths(cfg)["rep"] / "oot_report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = _cfg()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"freeze": freeze, "parity": parity, "score": score, "join": join_labels, "evaluate": evaluate}
    if cmd not in steps:
        raise SystemExit("dùng: python -m crs.oot [freeze|parity|score|join|evaluate]")
    steps[cmd](cfg)


if __name__ == "__main__":
    main()
