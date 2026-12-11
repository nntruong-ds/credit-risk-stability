"""Bước 7 — Challenger LightGBM + so sánh 4 mô hình (scorecard, LightGBM, XGBoost, CatBoost).

Chạy 2 pha (hoặc `make benchmark`):
  python -m crs.models.benchmark train   — CHỈ đọc train: early stopping tuần 0–51 → 52–59, học lại trên 0–59,
                                            lưu mô hình, rồi KHOÁ (sha256) spec + tiêu chí OOT + mô hình
  python -m crs.models.benchmark score   — kiểm hash, rồi đọc valid ĐÚNG 1 LẦN: Gini + CI, paired CI,
                                            chọn challenger theo quy tắc đã khoá, đồng thuận lý do từ chối
Phương án chốt sau thảo luận 3 vai + red team (huong_dan_du_an_1.md, PHẦN H).
"""
from __future__ import annotations

import gc
import json
import pickle
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

from crs.audit.leakage import apply_placeholder
from crs.config import ROOT, load_config, sample_note, set_seed
from crs.evaluate.metrics import (bootstrap_ci, by_period, gini, gini_stability, month_of, oe, paired_diff_ci,
                                  week_paired_diff_ci)
from crs.models.scorecard import reason_codes, sha256
from crs.split import load, view

SPEC_PATH = ROOT / "configs" / "benchmark_spec.yaml"
ACCEPT_PATH = ROOT / "configs" / "oot_acceptance.yaml"
GROUPS_PATH = ROOT / "configs" / "reason_groups.yaml"
SC_SPEC_PATH = ROOT / "configs" / "scorecard_spec.json"
_PATHS = load_config()["paths"]          # CRS_CONFIG=configs/config_full.yaml → models/full, reports/full
MODELS, REPORTS = _PATHS["models"], _PATHS["reports"]
GBMS = ("lgbm", "xgb", "catboost", "lgbm19")
FILES = {"lgbm": "lgbm_0_59.txt", "xgb": "xgb_0_59.json", "catboost": "catboost_0_59.cbm", "lgbm19": "lgbm19_0_59.txt"}
NA_CAT = "__NA__"


# ---------------------------------------------------------------------------------------------
# Khối nhỏ — hàm thuần, test được
# ---------------------------------------------------------------------------------------------
def refit_rounds(best_iter: int, n_full: int, n_fit: int) -> int:
    """Học lại trên nhiều dữ liệu hơn → tăng số cây theo tỷ lệ số hồ sơ (kiểm trong train: +0,014 Gini)."""
    return int(round(best_iter * n_full / n_fit))


def to_catboost(X: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    """CatBoost không nhận NaN ở cột danh mục → đổi thành chuỗi '__NA__'. Cột số giữ nguyên."""
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), NA_CAT).astype(str)
    return X


def select_challenger(gini_valid: dict[str, float], order: list[str], margin: float) -> str:
    """Mô hình ĐẦU TIÊN theo thứ tự đã khoá có Gini valid ≥ max − margin (theo ước lượng điểm)."""
    best = max(gini_valid[m] for m in order)
    return next(m for m in order if gini_valid[m] >= best - margin)


def group_of(features: list[str], cfg: dict) -> dict[str, str]:
    """Biến → nhóm lý do. Liệt kê tay (vars) thắng trước; sau đó regex theo thứ tự khối; không khớp → 'khac'."""
    explicit = {v: g["key"] for g in cfg["groups"] for v in g.get("vars", [])}
    out = {}
    for f in features:
        if f in explicit:
            out[f] = explicit[f]
            continue
        out[f] = next((g["key"] for g in cfg["groups"] for p in g.get("patterns", []) if re.search(p, f)), "khac")
    return out


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Hồi quy y theo logit(p): hệ số 1 = hình dạng xác suất đúng; < 1 = dự báo quá 'tự tin'."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(LogisticRegression(penalty=None).fit(np.log(p / (1 - p)).reshape(-1, 1), y).coef_[0, 0])


def top_group(contrib: pd.DataFrame, groups: dict[str, str]) -> pd.Series:
    """Nhóm đẩy rủi ro LÊN nhiều nhất (tổng đóng góp dương theo nhóm) của từng hồ sơ."""
    pos = contrib.clip(lower=0).T.groupby(pd.Series(groups)).sum().T
    return pos.idxmax(axis=1).where(pos.max(axis=1) > 0)


# ---------------------------------------------------------------------------------------------
# Học mô hình
# ---------------------------------------------------------------------------------------------
def _lgb_params(spec: dict) -> dict:
    c = spec["common"]
    return {"objective": "binary", "metric": "binary_logloss", "learning_rate": c["learning_rate"],
            "num_leaves": spec["lgbm"]["num_leaves"], "min_child_samples": spec["lgbm"]["min_child_samples"],
            "seed": c["seed"], "deterministic": True, "force_row_wise": True, "num_threads": c["threads"], "verbose": -1}


def early_stop(name: str, spec: dict, Xf, yf, Xe, ye, cats: list[str]) -> tuple[int, np.ndarray]:
    """Học trên Xf, dừng theo Xe (đuôi train) → (best_iter, dự báo trên Xe)."""
    c = spec["common"]
    if name.startswith("lgbm"):
        es = lgb.train(_lgb_params(spec), lgb.Dataset(Xf, yf), c["max_rounds"], valid_sets=[lgb.Dataset(Xe, ye)],
                       callbacks=[lgb.early_stopping(c["early_stopping_rounds"], verbose=False)])
        return es.best_iteration, es.predict(Xe, num_iteration=es.best_iteration)
    if name == "xgb":
        es = xgb.XGBClassifier(n_estimators=c["max_rounds"], early_stopping_rounds=c["early_stopping_rounds"], **_xgb_kw(spec))
        es.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
        best = es.best_iteration + 1                       # xgboost đánh số từ 0
        return best, es.predict_proba(Xe, iteration_range=(0, best))[:, 1]
    if name == "catboost":
        es = CatBoostClassifier(iterations=c["max_rounds"], od_type="Iter", od_wait=c["early_stopping_rounds"],
                                use_best_model=True, **_cb_kw(spec, cats))
        es.fit(to_catboost(Xf, cats), yf, eval_set=(to_catboost(Xe, cats), ye))
        return es.get_best_iteration() + 1, es.predict_proba(to_catboost(Xe, cats))[:, 1]
    raise ValueError(name)


def refit(name: str, spec: dict, Xa, ya, cats: list[str], n: int):
    """Học lại trên toàn bộ train với đúng n cây (n = refit_rounds(best_iter, …))."""
    if name.startswith("lgbm"):
        return lgb.train(_lgb_params(spec), lgb.Dataset(Xa, ya), n)
    if name == "xgb":
        return xgb.XGBClassifier(n_estimators=n, **_xgb_kw(spec)).fit(Xa, ya, verbose=False)
    if name == "catboost":
        return CatBoostClassifier(iterations=n, **_cb_kw(spec, cats)).fit(to_catboost(Xa, cats), ya)
    raise ValueError(name)


def _xgb_kw(spec: dict) -> dict:
    c = spec["common"]
    return dict(learning_rate=c["learning_rate"], max_depth=spec["xgb"]["max_depth"],
                min_child_weight=spec["xgb"]["min_child_weight"], tree_method=spec["xgb"]["tree_method"],
                max_cat_to_onehot=spec["xgb"]["max_cat_to_onehot"], enable_categorical=True,
                random_state=c["seed"], n_jobs=c["threads"], eval_metric="logloss")


def _cb_kw(spec: dict, cats: list[str]) -> dict:
    c = spec["common"]
    return dict(learning_rate=c["learning_rate"], depth=spec["catboost"]["depth"],
                l2_leaf_reg=spec["catboost"]["l2_leaf_reg"], random_seed=c["seed"],
                thread_count=c["threads"], cat_features=cats, verbose=False)


def save_model(name: str, model) -> Path:
    path = MODELS / FILES[name]
    model.save_model(str(path))
    return path


def load_model(name: str):
    path = str(MODELS / FILES[name])
    if name.startswith("lgbm"):
        return lgb.Booster(model_file=path)
    if name == "xgb":
        m = xgb.XGBClassifier()
        m.load_model(path)
        return m
    m = CatBoostClassifier()
    m.load_model(path)
    return m


def predict(name: str, model, X: pd.DataFrame, cats: list[str], chunk: int = 200_000) -> np.ndarray:
    if name.startswith("lgbm"):     # theo lô: LightGBM chép cả bảng sang numpy trước khi chấm
        return np.concatenate([model.predict(X.iloc[i:i + chunk]) for i in range(0, max(len(X), 1), chunk)])
    if name == "catboost":
        return model.predict_proba(to_catboost(X, cats))[:, 1]
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------------------------
# Pha 1: train (không đọc valid)
# ---------------------------------------------------------------------------------------------
def _inputs(cfg: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    audit = pd.read_csv(Path(cfg["paths"]["reports"]) / "feature_audit.csv")
    keep = audit[audit["action"] == "keep"]
    feats = keep["feature"].tolist()
    cats = keep.loc[keep["dtype"] == "VARCHAR", "feature"].tolist()
    placeholder = audit.loc[audit["placeholder_to_nan"], "feature"].tolist()
    sc_feats = json.loads(SC_SPEC_PATH.read_text(encoding="utf-8"))["features"]
    return feats, cats, placeholder, sc_feats


def models_to_run(spec: dict | None = None) -> list[str]:
    """Các GBM được học trong lần chạy này. Bản v2 (spec `run_models`) chỉ học lại LightGBM + LightGBM-19 biến:
    challenger đã chọn ở v1 (#22), không chọn lại."""
    spec = spec or yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    return list(spec.get("run_models", GBMS))


def freeze_files() -> list[Path]:
    return [ACCEPT_PATH, SPEC_PATH, GROUPS_PATH, SC_SPEC_PATH, REPORTS / "feature_audit.csv",
            MODELS / "scorecard.pkl"] + [MODELS / FILES[m] for m in models_to_run()]


def train_phase(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    feats, cats, placeholder, sc_feats = _inputs(cfg)
    (f0, f1), (e0, e1) = spec["windows"]["fit"], spec["windows"]["early_stop"]

    def window(cols: list[str], weeks: tuple[int, int] | None):
        """Đọc riêng từng cửa sổ tuần (Bước 8b: giữ cả train rồi cắt ra 3 bản sao thì hết RAM ở bản full)."""
        d = apply_placeholder(load(cfg, "train", columns=cols, week_range=weeks), placeholder)
        return d, view(d, cols), d["target"].to_numpy().astype(int)

    groups_cfg = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    groups = group_of(feats, groups_cfg)
    meta, sample = {}, None
    for name in models_to_run(spec):
        cols = sc_feats if name == "lgbm19" else feats
        cc = [c for c in cats if c in cols]
        t0 = time.time()
        _, Xe, ye = window(cols, (e0, e1))
        _, Xf, yf = window(cols, (f0, f1))
        best, p_es = early_stop(name, spec, Xf, yf, Xe, ye, cc)
        n_fit = len(Xf)
        del Xf, _
        gc.collect()
        d, Xa, ya = window(cols, None)
        n = refit_rounds(best, len(Xa), n_fit)
        model = refit(name, spec, Xa, ya, cc, n)
        secs = time.time() - t0
        save_model(name, model)
        p_all = predict(name, model, Xa, cc)
        meta[name] = {"features": cols, "categorical": cc, "best_iter": int(best), "n_trees": int(n),
                      "fit_seconds": round(secs, 1), "gini_es_52_59": gini(ye, p_es),
                      "gini_fit_0_59": gini(ya, p_all)}
        if name == "lgbm":
            sample = Xa.sample(20_000, random_state=cfg["seed"])
        del d, Xa
        gc.collect()
        print(f"{name}: best_iter {best} → {n} cây, {secs:.0f}s, Gini 52–59 {meta[name]['gini_es_52_59']:.3f}", flush=True)

    # Kiểm nhóm lý do TRƯỚC khi đọc valid: nhóm "khác" không được chiếm quá max_other_share tổng |đóng góp|
    lgbm = load_model("lgbm")
    contrib = pd.DataFrame(lgbm.predict(sample, pred_contrib=True)[:, :-1], columns=feats).abs().sum()
    other_share = float(contrib[[f for f in feats if groups[f] == "khac"]].sum() / contrib.sum())
    meta["_reason_groups"] = {"other_share_train": other_share, "max_other_share": groups_cfg["max_other_share"],
                              "n_other": sum(g == "khac" for g in groups.values())}
    if other_share > groups_cfg["max_other_share"]:
        raise SystemExit(f"Nhóm 'khác' chiếm {other_share:.0%} > {groups_cfg['max_other_share']:.0%}: sửa reason_groups.yaml")

    (MODELS / "benchmark_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes = [f"sha256 {p.relative_to(ROOT)}: {sha256(p)}" for p in freeze_files()]
    path = REPORTS / "benchmark_freeze.txt"
    if path.exists() and all(h in path.read_text(encoding="utf-8") for h in hashes):
        # Học lại ra đúng mô hình cũ (tất định) → GIỮ thời điểm khoá gốc
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"Chạy lại lúc {datetime.now():%Y-%m-%d %H:%M:%S}: hash khớp bản khoá gốc\n")
    else:
        lines = [f"Bước 7 khoá lúc {datetime.now():%Y-%m-%d %H:%M:%S} — trước khi đọc valid "
                 f"({spec.get('version_note', 'v1')})"] + hashes
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------------------------
# Pha 2: score (đọc valid đúng 1 lần)
# ---------------------------------------------------------------------------------------------
def check_freeze() -> None:
    text = (REPORTS / "benchmark_freeze.txt").read_text(encoding="utf-8")
    bad = [str(p.relative_to(ROOT)) for p in freeze_files() if f"{p.relative_to(ROOT)}: {sha256(p)}" not in text]
    if bad:
        raise SystemExit(f"File đã thay đổi sau khi khoá: {bad} — chạy lại pha train, không chấm valid.")


def score_phase(cfg: dict) -> dict:
    check_freeze()
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    meta = json.loads((MODELS / "benchmark_meta.json").read_text(encoding="utf-8"))
    feats, cats, placeholder, sc_feats = _inputs(cfg)
    n_boot = cfg["evaluation"]["bootstrap_iters"]
    valid = apply_placeholder(load(cfg, "valid", columns=feats), placeholder)
    y = valid["target"].to_numpy().astype(int)

    with (MODELS / "scorecard.pkl").open("rb") as fh:
        card = pickle.load(fh)
    preds = {"scorecard": card.predict_proba(valid[sc_feats])[:, 1]}
    for name in models_to_run(spec):
        preds[name] = predict(name, load_model(name), valid[meta[name]["features"]], meta[name]["categorical"])

    rows, monthly = [], []
    wk = valid["WEEK_NUM"].to_numpy()
    for name, p in preds.items():
        lo, hi = bootstrap_ci(y, p, n=n_boot)
        vs_lgbm = paired_diff_ci(y, preds["lgbm"], p, n=n_boot)
        vs_sc = paired_diff_ci(y, preds["scorecard"], p, n=n_boot)
        vs_sc_wk = week_paired_diff_ci(y, preds["scorecard"], p, wk, n=n_boot)
        m = meta.get(name, {})
        rows.append({"model": name, "n_features": len(m.get("features", sc_feats)), "gini_valid": gini(y, p),
                     "ci_lo": lo, "ci_hi": hi, "diff_vs_lgbm": vs_lgbm["diff"], "diff_vs_lgbm_lo": vs_lgbm["lo"],
                     "diff_vs_lgbm_hi": vs_lgbm["hi"], "diff_vs_scorecard": vs_sc["diff"],
                     "diff_vs_sc_lo": vs_sc["lo"], "diff_vs_sc_hi": vs_sc["hi"],
                     "diff_vs_sc_wk_lo": vs_sc_wk["lo"], "diff_vs_sc_wk_hi": vs_sc_wk["hi"],
                     "gini_stability": gini_stability(by_period(valid, p, "WEEK_NUM")),
                     "gini_es_52_59": m.get("gini_es_52_59"), "gini_fit_0_59": m.get("gini_fit_0_59"),
                     "oe": oe(y, p), "slope": calibration_slope(y, p), "best_iter": m.get("best_iter"),
                     "n_trees": m.get("n_trees"), "fit_seconds": m.get("fit_seconds"),
                     "reason_codes": name in ("scorecard", "lgbm", "lgbm19")})
        monthly.append(by_period(valid.assign(month=month_of(valid)), p, "month").assign(model=name))
    table = pd.DataFrame(rows)
    gv = dict(zip(table["model"], table["gini_valid"]))
    sel = spec["selection"]
    challenger = spec.get("challenger_fixed") or select_challenger(gv, sel["order"], sel["margin"])

    agree = reason_agreement(cfg, card, valid, sc_feats, feats, preds["scorecard"])
    reports = Path(cfg["paths"]["reports"])
    table.to_csv(reports / "benchmark.csv", index=False)
    pd.concat(monthly).to_csv(reports / "benchmark_monthly.csv", index=False)
    (MODELS / "challenger.json").write_text(json.dumps({"challenger": challenger, "gini_valid": gv,
                                                        "rule": sel["rule"], "margin": sel["margin"]},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    return {"table": table, "monthly": pd.concat(monthly), "challenger": challenger, "agree": agree,
            "meta": meta, "spec": spec, "deciles": deciles(y, preds), "cross": cross_quintile(y, preds)}


def reason_agreement(cfg: dict, card, valid: pd.DataFrame, sc_feats: list[str], feats: list[str],
                     p_sc: np.ndarray) -> dict:
    """Trên 20% hồ sơ valid có điểm scorecard TỆ nhất (chỉ dùng X): lý do số 1 (cấp nhóm) của 2 mô hình có trùng không."""
    groups = group_of(feats, yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8")))
    worst = valid.loc[p_sc >= np.quantile(p_sc, 0.8)]
    ref = pd.read_csv(MODELS / "reason_reference.csv", index_col=0)["reference_points"]
    rc = reason_codes(card, worst[sc_feats], ref, min_loss=cfg["scorecard"]["reason_min_loss"])
    sc_top = rc["reason_1"].str.replace("Không có thông tin về ", "", regex=False).map(groups)
    contrib = pd.DataFrame(load_model("lgbm").predict(worst[feats], pred_contrib=True)[:, :-1],
                           columns=feats, index=worst.index)
    lg_top = top_group(contrib, groups)
    both = sc_top.notna() & lg_top.notna()
    match = (sc_top[both] == lg_top[both]).to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    boots = [match[rng.integers(0, len(match), len(match))].mean() for _ in range(cfg["evaluation"]["bootstrap_iters"])]
    ps, pl = sc_top[both].value_counts(normalize=True), lg_top[both].value_counts(normalize=True)
    out = {"n": int(both.sum()), "agree": float(match.mean()), "lo": float(np.percentile(boots, 2.5)),
           "hi": float(np.percentile(boots, 97.5)), "chance": float((ps * pl.reindex(ps.index).fillna(0)).sum()),
           "sc_dist": ps.round(3).to_dict(), "lgbm_dist": pl.round(3).to_dict()}
    pd.DataFrame({"scorecard": sc_top, "lgbm": lg_top}).to_csv(Path(cfg["paths"]["reports"]) / "reason_agreement.csv")
    return out


def deciles(y: np.ndarray, preds: dict) -> pd.DataFrame:
    """Bad rate theo decile rủi ro (1 = rủi ro thấp nhất) của từng mô hình — xem thứ tự có đảo không."""
    out = {}
    for name in ("scorecard", "lgbm"):
        d = pd.qcut(pd.Series(preds[name]).rank(method="first"), 10, labels=range(1, 11))
        out[name] = pd.Series(y).groupby(d.to_numpy(), observed=True).mean()
    return pd.DataFrame(out)


def cross_quintile(y: np.ndarray, preds: dict) -> pd.DataFrame:
    """Bảng chéo quintile rủi ro scorecard × LightGBM: hai mô hình bất đồng ở đâu (mô tả, chưa có cut-off)."""
    q = {k: pd.qcut(pd.Series(preds[k]).rank(method="first"), 5, labels=range(1, 6)) for k in ("scorecard", "lgbm")}
    df = pd.DataFrame({"sc": q["scorecard"], "lgbm": q["lgbm"], "y": y})
    return df.groupby(["sc", "lgbm"], observed=True)["y"].agg(n="size", bad="sum", bad_rate="mean").reset_index()


def write_report(cfg: dict, res: dict) -> Path:
    t, a, meta = res["table"], res["agree"], res["meta"]
    freeze = (REPORTS / "benchmark_freeze.txt").read_text(encoding="utf-8").splitlines()[0]
    names = {"scorecard": "Scorecard (champion, 19 biến)", "lgbm": "LightGBM", "xgb": "XGBoost",
             "catboost": "CatBoost", "lgbm19": "LightGBM trên 19 biến scorecard (chẩn đoán)"}
    lines = ["# Bước 7 — Challenger + so sánh 4 mô hình", "",
             f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. {sample_note(cfg)}. {freeze}. Mọi mô hình học cuối trên tuần 0–59 "
             "(GBM: early stopping 0–51 → 52–59, rồi học lại với số cây × n(0–59)/n(0–51)). So sánh **hệ thống với hệ thống**: "
             f"scorecard 19 biến, GBM {len(meta['lgbm']['features'])} biến.", "",
             "## Kết quả trên valid (tuần 60–74) — đọc 1 lần", "",
             "| Mô hình | Biến | Gini valid (CI 95%) | Chênh vs LightGBM (paired CI) | Chênh vs scorecard (paired CI · CI theo tuần) | Metric ổn định Kaggle | Gini 52–59 | Gini học 0–59 | O/E | Slope | Số cây | Thời gian học |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in t.itertuples():
        es = f"{r.gini_es_52_59:.3f}" if pd.notna(r.gini_es_52_59) else "—"
        fit = f"{r.gini_fit_0_59:.3f}" if pd.notna(r.gini_fit_0_59) else "—"
        lines.append(f"| {names[r.model]} | {r.n_features} | **{r.gini_valid:.3f}** ({r.ci_lo:.3f}–{r.ci_hi:.3f}) | "
                     f"{r.diff_vs_lgbm:+.3f} ({r.diff_vs_lgbm_lo:+.3f}…{r.diff_vs_lgbm_hi:+.3f}) | "
                     f"{r.diff_vs_scorecard:+.3f} ({r.diff_vs_sc_lo:+.3f}…{r.diff_vs_sc_hi:+.3f} · "
                     f"{r.diff_vs_sc_wk_lo:+.3f}…{r.diff_vs_sc_wk_hi:+.3f}) | {r.gini_stability:.3f} | {es} | {fit} | "
                     f"{r.oe:.2f} | {r.slope:.2f} | {int(r.n_trees) if pd.notna(r.n_trees) else '—'} | "
                     f"{f'{r.fit_seconds:.0f} s' if pd.notna(r.fit_seconds) else '—'} |")
    if res["spec"].get("challenger_fixed"):
        lines += ["", f"**Challenger: `{res['challenger']}`** — giữ lựa chọn của v1 (decision log #22), không chọn lại. "
                  "XGBoost/CatBoost không học lại ở v2; kết quả v1 của chúng: `reports/v1/benchmark_report.md`.", ""]
    else:
        lines += ["", f"**Challenger được chọn: `{res['challenger']}`** — quy tắc khoá trước: {res['spec']['selection']['rule']} "
                  f"(margin {res['spec']['selection']['margin']}).", ""]
    lines += ["Metric ổn định Kaggle = trung bình Gini tuần + 88·min(0, độ dốc) − 0,5·độ lệch chuẩn phần dư (tuần ít ca vỡ "
              "nợ → nhiễu lớn ở mẫu 20%). CI theo tuần = rút lại cả tuần (rộng hơn, trung thực hơn CI theo hồ sơ).", "",
              "## Bad rate theo decile rủi ro (1 = thấp nhất)", "", "| Decile | Scorecard | LightGBM |", "|---:|---:|---:|"]
    lines += [f"| {i} | {r.scorecard:.2%} | {r.lgbm:.2%} |" for i, r in res["deciles"].iterrows()]
    cr = res["cross"]
    lines += ["", "## Hai mô hình bất đồng ở đâu (quintile rủi ro, 5 = rủi ro cao nhất)", "",
              "| Scorecard \\ LightGBM | " + " | ".join(str(i) for i in range(1, 6)) + " |", "|---|" + "---:|" * 5]
    for i in range(1, 6):
        cells = []
        for j in range(1, 6):
            c = cr[(cr["sc"] == i) & (cr["lgbm"] == j)]
            cells.append(f"{int(c['n'].iloc[0]):,} / {c['bad_rate'].iloc[0]:.1%}" if len(c) else "—")
        lines.append(f"| **{i}** | " + " | ".join(cells) + " |")
    lines += ["", "Ô = số hồ sơ / bad rate.", "",
              "## Gini theo tháng", "", "| Tháng | Vỡ nợ | " + " | ".join(names[m].split(" (")[0] for m in t["model"]) + " |",
              "|---|---:|" + "---:|" * len(t)]
    mo = res["monthly"].pivot_table(index="month", columns="model", values="gini")
    nb = res["monthly"].drop_duplicates("month").set_index("month")["n_bad"]
    for mth in mo.index:
        lines.append(f"| {mth}{' ⚠️' if nb[mth] < 30 else ''} | {nb[mth]} | " + " | ".join(f"{mo.loc[mth, m]:.3f}" for m in t["model"]) + " |")
    lines += ["", "## Lý do từ chối: scorecard vs LightGBM (20% hồ sơ valid có điểm scorecard tệ nhất, cấp nhóm)", "",
              f"- Trùng lý do số 1: **{a['agree']:.0%}** (CI {a['lo']:.0%}–{a['hi']:.0%}) trên {a['n']:,} hồ sơ; "
              f"nếu chọn ngẫu nhiên theo phân bố: {a['chance']:.0%}",
              f"- Phân bố lý do số 1 — scorecard: {a['sc_dist']}",
              f"- Phân bố lý do số 1 — LightGBM: {a['lgbm_dist']}",
              f"- Nhóm 'khác' chiếm {meta['_reason_groups']['other_share_train']:.0%} tổng |đóng góp| LightGBM trên train "
              f"({meta['_reason_groups']['n_other']} biến) — kiểm trước khi đọc valid.", ""]
    path = Path(cfg["paths"]["reports"]) / "benchmark_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = load_config()
    phase = sys.argv[1] if len(sys.argv) > 1 else "train"
    if phase == "train":
        train_phase(cfg)
        print((REPORTS / "benchmark_freeze.txt").read_text(encoding="utf-8"))
    elif phase == "score":
        print(write_report(cfg, score_phase(cfg)).read_text(encoding="utf-8"))
    else:
        raise SystemExit("dùng: python -m crs.models.benchmark [train|score]")


if __name__ == "__main__":
    main()
