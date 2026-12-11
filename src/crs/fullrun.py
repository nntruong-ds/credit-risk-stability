"""Bước 8b — chạy 1 lần trên 100% dữ liệu: ƯỚC LƯỢNG LẠI, không chọn lại (decision log #28).

Chạy với CRS_CONFIG=configs/config_full.yaml (hoặc `make full`), theo thứ tự:
  python -m crs.fullrun seed        — tạo reports/full, models/full; chép file chọn biến ĐÃ KHOÁ của bản dev
  (python -m crs.features.build)    — dựng feature 100% hồ sơ
  python -m crs.fullrun check-data  — kiểm tra dừng #1 (số hàng) + #2 (tái lập feature trên đúng hồ sơ dev)
  python -m crs.fullrun phase-a     — Pha A trên full CHỈ để chẩn đoán (không nhãn): cột mới vi phạm R3/R3b → bỏ
  (scorecard refit → benchmark train/score → calibrate freeze/predict/calibrate, như bản dev)
  python -m crs.fullrun report      — kiểm tra dừng #3–#8, bảng dev vs full, Gini 80% valid chưa nhìn / 20% đã nhìn,
                                      oot_ref.json (ngưỡng OOT điền sẵn), khoá step8b_freeze.txt
Không đọc nhãn OOT ở bất kỳ đâu: mọi truy vấn có điều kiện WEEK_NUM ≤ 74 hoặc chỉ đọc X.
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from crs.audit.rules import RULES_PATH, column_stats, decide, load_rules, sha256
from crs.config import DEFAULT_CONFIG, ROOT, config_path, load_config
from crs.evaluate.metrics import (bootstrap_ci, by_period, gini, gini_stability, ks, oe, paired_diff_ci,
                                  week_bootstrap_ci, week_paired_diff_ci)
from crs.features.build import META
from crs.features.categorical import OTHER

DEV = load_config(DEFAULT_CONFIG)                     # bản dev: đường dẫn gốc reports/, models/
DEV_IDS = ROOT / "data" / "interim" / "full" / "dev_case_ids.parquet"
DEV_PREDS = ROOT / "data" / "interim" / "full" / "dev_preds_0_74.parquet"
LOGS = ROOT / "data" / "interim" / "full" / "logs"
SEED_FILES = ["feature_audit.csv", "audit_phase_a.csv", "audit_freeze.txt", "scorecard_freeze.txt",
              "scorecard_iv.csv", "scorecard_selection_log.csv", "scorecard_curve.csv"]
SPECS = ["configs/scorecard_spec.json", "configs/benchmark_spec.yaml", "configs/calibration_spec.yaml",
         "configs/oot_acceptance.yaml", "configs/reason_groups.yaml", "configs/leakage_rules.yaml",
         "configs/manual_review.yaml"]
# Kiểm tra dừng ghi sẵn trong decision log #28 — KHÔNG sửa sau khi chạy
LIMITS = {"spearman_min": 0.95, "paired": {"scorecard": (-0.02, 0.03), "lgbm": (-0.02, 0.05)},
          "slope": (0.8, 1.2), "anchor_pp": 0.003, "approval_pp": 0.03, "cut_points": 10.0}


def _full_cfg() -> dict:
    cfg = load_config()
    if cfg.get("dev_sample_mod"):
        raise SystemExit("Đang dùng config bản dev — chạy với CRS_CONFIG=configs/config_full.yaml")
    return cfg


# ---------------------------------------------------------------------------------------------
# Chuẩn bị + kiểm tra dữ liệu
# ---------------------------------------------------------------------------------------------
def seed(cfg: dict) -> None:
    """Thư mục đầu ra bản full + các file chọn biến đã khoá của bản dev (scorecard refit đọc chúng)."""
    rep, mod = Path(cfg["paths"]["reports"]), Path(cfg["paths"]["models"])
    rep.mkdir(parents=True, exist_ok=True)
    mod.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    for f in SEED_FILES:
        shutil.copy(Path(DEV["paths"]["reports"]) / f, rep / f)
    print(f"Đã chép {len(SEED_FILES)} file khoá của bản dev vào {rep.relative_to(ROOT)}")


def row_counts(cfg: dict) -> dict:
    """Kiểm tra #1: số hồ sơ theo cửa sổ — chỉ đếm WEEK_NUM, không đọc nhãn."""
    f = cfg["paths"]["features"]
    q = lambda lo, hi: duckdb.sql(f"SELECT count(*) FROM read_parquet('{f}') WHERE WEEK_NUM BETWEEN {lo} AND {hi}").fetchone()[0]
    n = {"fit_0_51": q(0, 51), "es_52_59": q(52, 59), "valid_60_74": q(60, 74), "oot_75_91": q(75, 91)}
    n["unique_case_id"] = duckdb.sql(f"SELECT count(DISTINCT case_id) FROM read_parquet('{f}')").fetchone()[0]
    n["rows"] = duckdb.sql(f"SELECT count(*) FROM read_parquet('{f}')").fetchone()[0]
    return n


def reproducibility(cfg: dict) -> pd.DataFrame:
    """Kiểm tra #2: trên đúng 305.972 hồ sơ của bản dev, feature full phải BẰNG feature dev.

    Cột số: bằng nhau ở độ chính xác float32 — đúng kiểu mô hình dùng (split.load). Số lệch ở float64 vẫn được đếm
    (`n_diff_exact`): avg() song song cộng theo thứ tự khác khi đổi số lô → lệch ~1e-15 tương đối (decision log #29).
    Cột danh mục: NULL phải khớp NULL; giá trị bằng nhau ở mọi chỗ dev ≠ OTHER (bản full học bảng mã trên 5× dữ liệu
    nên một số mức hiếm ở dev — đã gộp thành OTHER — được giữ lại ở full).
    """
    dev_f, full_f = DEV["paths"]["features"], cfg["paths"]["features"]
    con = duckdb.connect()
    con.execute("SET memory_limit = '2GB'")
    schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{dev_f}')").fetchall()
    cols = [(n, t) for n, t, *_ in schema if n != "case_id"]
    rows = []
    for i in range(0, len(cols), 100):                 # 100 cột / truy vấn cho nhẹ RAM
        part = cols[i:i + 100]
        exprs, exact = [], []
        for n, t in part:
            if n == "target":
                cond = "d.WEEK_NUM <= 74 AND d.target IS DISTINCT FROM f.target"      # không so nhãn OOT
            elif t == "VARCHAR":
                cond = (f"(d.\"{n}\" IS NULL) <> (f.\"{n}\" IS NULL) OR "
                        f"(d.\"{n}\" <> '{OTHER}' AND d.\"{n}\" IS DISTINCT FROM f.\"{n}\")")
            elif t in ("DATE",) or n in META:
                cond = f"d.\"{n}\" IS DISTINCT FROM f.\"{n}\""
            else:
                cond = f"CAST(d.\"{n}\" AS FLOAT) IS DISTINCT FROM CAST(f.\"{n}\" AS FLOAT)"
                exact.append(f'sum(CASE WHEN d."{n}" IS DISTINCT FROM f."{n}" THEN 1 ELSE 0 END) AS "x_{n}"')
            exprs.append(f'sum(CASE WHEN {cond} THEN 1 ELSE 0 END) AS "{n}"')
        r = con.execute(f"""SELECT {', '.join(exprs + exact)} FROM read_parquet('{dev_f}') d
                            JOIN read_parquet('{full_f}') f USING (case_id)""").df().iloc[0]
        rows += [{"feature": n, "dtype": t, "n_diff": int(r[n]), "n_diff_exact": int(r.get(f"x_{n}", r[n]))}
                 for n, t in part]
    n_join = con.execute(f"""SELECT count(*) FROM read_parquet('{dev_f}') d
                             JOIN read_parquet('{full_f}') f USING (case_id)""").fetchone()[0]
    con.close()
    out = pd.DataFrame(rows)
    out.attrs["n_join"] = n_join
    return out


def category_levels(cfg: dict) -> pd.DataFrame:
    dev = json.loads(Path(DEV["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    full = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    return pd.DataFrame([{"feature": c, "levels_dev": len(dev.get(c, [])), "levels_full": len(full.get(c, []))}
                         for c in full])


def check_data(cfg: dict) -> None:
    rep = Path(cfg["paths"]["reports"])
    n = row_counts(cfg)
    rep_df = reproducibility(cfg)
    rep_df.to_csv(rep / "check_reproducibility.csv", index=False)
    category_levels(cfg).to_csv(rep / "category_levels_dev_vs_full.csv", index=False)
    (rep / "check_data.json").write_text(json.dumps({"rows": n, "n_join_dev": rep_df.attrs["n_join"],
                                                     "n_features_diff": int((rep_df["n_diff"] > 0).sum()),
                                                     "n_features_diff_float64": int((rep_df["n_diff_exact"] > 0).sum()),
                                                     "n_values_diff_float64": int(rep_df["n_diff_exact"].sum())},
                                                    indent=2), encoding="utf-8")
    print(json.dumps(n, indent=1))
    bad = rep_df[rep_df["n_diff"] > 0]
    print(f"Tái lập trên {rep_df.attrs['n_join']:,} hồ sơ dev: {len(bad)} cột khác")
    expect = {"fit_0_51": 1_065_921, "es_52_59": 153_228, "valid_60_74": 124_132}
    fails = [k for k, v in expect.items() if n[k] != v]
    if n["rows"] != n["unique_case_id"]:
        fails.append("case_id trùng")
    if rep_df.attrs["n_join"] != 305_972:
        fails.append(f"chỉ khớp {rep_df.attrs['n_join']} hồ sơ dev")
    if len(bad):
        fails.append(f"{len(bad)} cột khác bản dev: {bad['feature'].head(10).tolist()}")
    if fails:
        raise SystemExit(f"KIỂM TRA DỪNG #1/#2 HỎNG: {fails} — dừng, ghi decision log")
    print("Kiểm tra #1 (số hàng) và #2 (tái lập) ĐẠT")


def phase_a(cfg: dict) -> None:
    """Pha A trên full, chỉ X tuần train. Quy tắc bất đối xứng (#28): biến đang giữ mà nay vi phạm R3/R3b → bỏ
    (chặt hơn); chạm 1 trong 19 biến scorecard → dừng; mọi thay đổi khác (R4/R5, cột bị loại nay 'đạt') chỉ báo cáo."""
    rep = Path(cfg["paths"]["reports"])
    rules = load_rules(RULES_PATH)
    kept_map = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    full = decide(column_stats(cfg, rules), rules, kept_map)
    dev = pd.read_csv(Path(DEV["paths"]["reports"]) / "feature_audit.csv")
    m = dev[["feature", "action", "action_a"]].merge(full[["feature", "action_a", "reason_a"]], on="feature",
                                                      how="left", suffixes=("_dev", "_full"))
    changed = m[m["action_a_dev"] != m["action_a_full"]]
    changed.to_csv(rep / "phase_a_full_diagnostic.csv", index=False)
    new_r3 = m[(m["action"] == "keep") & m["reason_a"].fillna("").str.startswith("R3")]["feature"].tolist()
    sc = json.loads((ROOT / "configs" / "scorecard_spec.json").read_text(encoding="utf-8"))["features"]
    print(f"Pha A full: {len(changed)} cột đổi hành động so với dev (chỉ báo cáo); vi phạm R3/R3b mới: {new_r3}")
    if set(new_r3) & set(sc):
        raise SystemExit(f"Biến scorecard vi phạm R3/R3b trên full: {set(new_r3) & set(sc)} — dừng, ghi decision log")
    if new_r3:
        audit = pd.read_csv(rep / "feature_audit.csv")
        audit.loc[audit["feature"].isin(new_r3), "action"] = "drop_8b_r3"
        audit.to_csv(rep / "feature_audit.csv", index=False)
        print(f"Đã bỏ {len(new_r3)} cột khỏi LightGBM (feature_audit bản full)")


# ---------------------------------------------------------------------------------------------
# Báo cáo + kiểm tra dừng #3–#8 + khoá
# ---------------------------------------------------------------------------------------------
def three_ginis(va: pd.DataFrame, col: str, seen: np.ndarray, n_boot: int) -> dict:
    """Gini trên valid full / 80% chưa từng nhìn / 20% đã nhìn 15 lần — kèm CI theo hồ sơ và theo tuần."""
    out = {}
    for name, mask in (("full", np.ones(len(va), bool)), ("fresh80", ~seen), ("seen20", seen)):
        d = va[mask]
        y, p, w = d["target"].to_numpy(), d[col].to_numpy(), d["WEEK_NUM"].to_numpy()
        out[name] = {"n": int(len(d)), "n_bad": int(y.sum()), "gini": gini(y, p),
                     "ci": bootstrap_ci(y, p, n=n_boot), "ci_week": week_bootstrap_ci(y, p, w, n=n_boot)}
    return out


def stop_checks(cfg: dict, va: pd.DataFrame, dev_va: pd.DataFrame, cal: dict, dev_cal: dict, meta: dict,
                n_boot: int) -> list[dict]:
    """Kiểm tra dừng #3–#8 (#1–#2 ở check-data). Mỗi dòng: tên, giá trị, ngưỡng, đạt?"""
    rows = []
    add = lambda k, name, value, rule, ok: rows.append({"#": k, "check": name, "value": value, "rule": rule, "ok": bool(ok)})

    # #3 spec không đổi so với lúc khoá bản dev (Bước 7–8)
    text = "".join((Path(DEV["paths"]["reports"]) / f).read_text(encoding="utf-8")
                   for f in ("benchmark_freeze.txt", "step8_freeze.txt", "scorecard_freeze.txt", "audit_freeze.txt"))
    for s in SPECS:                                   # manual_review.yaml: hash do Pha B v2 ghi vào audit_freeze.txt
        add(3, f"hash {s}", sha256(ROOT / s)[:12], "khớp file khoá bản dev", sha256(ROOT / s) in text)

    # #4 scorecard: đủ 19 biến, mọi hệ số âm, Spearman điểm dev vs full trên cùng 20% hồ sơ valid
    with (Path(cfg["paths"]["models"]) / "scorecard.pkl").open("rb") as fh:
        card = pickle.load(fh)
    spec = json.loads((ROOT / "configs" / "scorecard_spec.json").read_text(encoding="utf-8"))["features"]
    coef = card.estimator_.coef_.ravel()
    add(4, "19 biến scorecard còn đủ", len(card.binning_process_.variable_names), "= 19",
        list(card.binning_process_.variable_names) == spec)
    add(4, "mọi hệ số âm (cùng dấu bản dev)", f"{int((coef < 0).sum())}/{len(coef)}", "19/19", (coef < 0).all())
    j = dev_va.merge(va, on="case_id", suffixes=("_dev", "_full"))
    rho = spearmanr(j["score_scorecard_dev"], j["score_scorecard_full"]).statistic
    add(4, "Spearman điểm scorecard dev vs full (20% valid đã nhìn)", round(rho, 4), f"≥ {LIMITS['spearman_min']}",
        rho >= LIMITS["spearman_min"])

    # #5 Gini mô hình full − mô hình dev trên CÙNG các hồ sơ (paired)
    for m in ("scorecard", "lgbm"):
        d = paired_diff_ci(j["target_dev"], j[f"p_{m}_dev"], j[f"p_{m}_full"], n=n_boot)
        lo, hi = LIMITS["paired"][m]
        add(5, f"Gini full − dev, {m} (paired, 20% valid)", f"{d['diff']:+.4f} (CI {d['lo']:+.3f}…{d['hi']:+.3f})",
            f"trong [{lo:+.2f}; {hi:+.2f}]", lo <= d["diff"] <= hi)

    # #6 LightGBM vẫn hơn scorecard (CI theo tuần, valid full); số cây chưa chạm trần
    d = week_paired_diff_ci(va["target"], va["p_scorecard"], va["p_lgbm"], va["WEEK_NUM"], n=n_boot)
    add(6, "LightGBM − scorecard (valid full, CI theo tuần)", f"{d['diff']:+.4f} (CI {d['lo']:+.3f}…{d['hi']:+.3f})",
        "cận dưới > 0", d["lo"] > 0)
    max_rounds = yaml.safe_load((ROOT / "configs" / "benchmark_spec.yaml").read_text(encoding="utf-8"))["common"]["max_rounds"]
    add(6, "best_iter LightGBM", meta["lgbm"]["best_iter"], f"< {max_rounds}", meta["lgbm"]["best_iter"] < max_rounds)

    # #7 slope trong dải; #8 neo, tỷ lệ duyệt, điểm cut gần bản dev
    lo, hi = LIMITS["slope"]
    for m, c in cal["calibration"].items():
        add(7, f"slope valid {m}", round(c["slope_valid"], 3), f"trong [{lo}; {hi}]", lo <= c["slope_valid"] <= hi)
    a_full, a_dev = cal["calibration"]["scorecard"]["anchor"], dev_cal["calibration"]["scorecard"]["anchor"]
    add(8, "mức neo tuần 0–74", f"{a_full:.4%} (dev {a_dev:.4%})", f"± {LIMITS['anchor_pp'] * 100:.1f} điểm %",
        abs(a_full - a_dev) <= LIMITS["anchor_pp"])
    r_full, r_dev = cal["cutoff"]["approval_valid"], dev_cal["cutoff"]["approval_valid"]
    add(8, "tỷ lệ duyệt valid", f"{r_full:.2%} (dev {r_dev:.2%})", f"± {LIMITS['approval_pp'] * 100:.0f} điểm %",
        abs(r_full - r_dev) <= LIMITS["approval_pp"])
    s_full, s_dev = cal["cutoff"]["scorecard_score"], dev_cal["cutoff"]["scorecard_score"]
    add(8, "điểm cut-off", f"{s_full:.1f} (dev {s_dev:.1f})", f"± {LIMITS['cut_points']:.0f} điểm",
        abs(s_full - s_dev) <= LIMITS["cut_points"])
    return rows


def run_logs() -> pd.DataFrame:
    """Thời gian + đỉnh RAM từng bước (từ /usr/bin/time -v trong data/interim/full/logs)."""
    rows = []
    for f in sorted(LOGS.glob("*.log")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", t)
        el = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", t)
        rows.append({"step": f.stem, "elapsed": el.group(1) if el else "", "peak_gb": round(int(rss.group(1)) / 2**20, 2) if rss else np.nan})
    return pd.DataFrame(rows)


def report(cfg: dict) -> None:
    rep, mod = Path(cfg["paths"]["reports"]), Path(cfg["paths"]["models"])
    n_boot = cfg["evaluation"]["bootstrap_iters"]
    preds = pd.read_parquet(cfg["paths"]["preds"])
    va = preds[preds["split"] == "valid"].reset_index(drop=True)
    dev_preds = pd.read_parquet(DEV_PREDS)
    dev_va = dev_preds[dev_preds["split"] == "valid"]
    seen = va["case_id"].isin(pd.read_parquet(DEV_IDS)["case_id"]).to_numpy()
    cal = json.loads((mod / "calibration.json").read_text(encoding="utf-8"))
    dev_cal = json.loads((Path(DEV["paths"]["models"]) / "calibration.json").read_text(encoding="utf-8"))
    meta = json.loads((mod / "benchmark_meta.json").read_text(encoding="utf-8"))
    dev_meta = json.loads((Path(DEV["paths"]["models"]) / "benchmark_meta.json").read_text(encoding="utf-8"))
    data_chk = json.loads((rep / "check_data.json").read_text(encoding="utf-8"))

    g = {m: three_ginis(va, f"p_{m}", seen, n_boot) for m in ("scorecard", "lgbm")}
    weekly = {m: gini_stability(by_period(va, va[f"p_{m}"], "WEEK_NUM")) for m in ("scorecard", "lgbm")}
    checks = pd.DataFrame(stop_checks(cfg, va, dev_va, cal, dev_cal, meta, n_boot))
    checks.to_csv(rep / "step8b_checks.csv", index=False)
    out_ci = {}
    for name, folder in (("full", rep), ("dev", Path(DEV["paths"]["reports"]))):
        gr = pd.read_csv(folder / "master_scale.csv").query("split == 'valid'")
        out_ci[name] = gr.groupby("model")["pd_in_ci"].apply(lambda s: f"{int((~s).sum())}/{len(s)}").to_dict()

    acc = yaml.safe_load((ROOT / "configs" / "oot_acceptance.yaml").read_text(encoding="utf-8"))
    ref = {"scorecard": g["scorecard"]["full"]["gini"], "lgbm": g["lgbm"]["full"]["gini"]}
    oot_ref = {
        "definition": "ref = Gini của mô hình bản full trên 100% valid (tuần 60–74), tính 1 lần ở Bước 8b",
        "computed_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "oot_acceptance_version": acc["version"],
        "models": {m: {"ref_gini_valid_full": ref[m], "pass_if_gini_ge": 0.90 * ref[m], "fail_if_gini_lt": 0.80 * ref[m],
                       "monthly_amber_if_lt": 0.75 * ref[m],
                       "fresh80": g[m]["fresh80"]["gini"], "seen20": g[m]["seen20"]["gini"]} for m in ref},
        "champion": "scorecard", "challenger": "lgbm",
        "cutoff": {k: cal["cutoff"][k] for k in ("pd_star", "scorecard_score", "lgbm_pd", "review_zone_pd", "approval_valid", "rule")},
        "calibration": {m: {k: c[k] for k in ("method", "a", "b", "slope_valid", "anchor")} for m, c in cal["calibration"].items()},
    }
    (rep / "oot_ref.json").write_text(json.dumps(oot_ref, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    fmt = lambda d: f"{d['gini']:.3f} ({d['ci'][0]:.3f}–{d['ci'][1]:.3f} · tuần {d['ci_week'][0]:.3f}–{d['ci_week'][1]:.3f})"
    dev_g = {m: gini(dev_va["target"], dev_va[f"p_{m}"]) for m in ("scorecard", "lgbm")}
    lines = [
        "# Bước 8b — Chạy 1 lần trên 100% dữ liệu (ước lượng lại, không chọn lại)", "",
        f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. Quy tắc + cam kết: `reports/decision_log.md` #28 (ghi trước khi chạy). "
        f"Config: `configs/config_full.yaml` (khác bản dev đúng các dòng chú thích '8b').", "",
        "## 1. Kiểm tra dừng (ghi sẵn ở #28)", "",
        f"- #1 Số hàng: train 0–51 **{data_chk['rows']['fit_0_51']:,}**, 52–59 **{data_chk['rows']['es_52_59']:,}**, "
        f"valid **{data_chk['rows']['valid_60_74']:,}** (OOT {data_chk['rows']['oot_75_91']:,} hồ sơ — chỉ đếm, không đọc nhãn) ✅",
        f"- #2 Tái lập: trên {data_chk['n_join_dev']:,} hồ sơ của bản dev, {data_chk['n_features_diff']} cột khác "
        "(cột danh mục chỉ so ở chỗ bản dev ≠ OTHER) ✅", "",
        "| # | Kiểm tra | Giá trị | Ngưỡng | Đạt |", "|---:|---|---|---|:---:|"]
    lines += [f"| {r['#']} | {r['check']} | {r['value']} | {r['rule']} | {'✅' if r['ok'] else '❌'} |" for _, r in checks.iterrows()]
    lines += ["", f"**Kết luận: {'MỌI kiểm tra dừng ĐẠT → dùng kết quả bản full' if checks['ok'].all() else 'CÓ kiểm tra HỎNG → DỪNG, không mở OOT'}.**", "",
              "## 2. Dev (mẫu 20%) vs full (100%)", "",
              "| | Scorecard dev | Scorecard full | LightGBM dev | LightGBM full |", "|---|---:|---:|---:|---:|",
              f"| Hồ sơ train / valid | {(dev_preds['split'] == 'train').sum():,} / {len(dev_va):,} | "
              f"{data_chk['rows']['fit_0_51'] + data_chk['rows']['es_52_59']:,} / {len(va):,} | "
              f"{(dev_preds['split'] == 'train').sum():,} / {len(dev_va):,} | "
              f"{data_chk['rows']['fit_0_51'] + data_chk['rows']['es_52_59']:,} / {len(va):,} |",
              f"| Gini valid | {dev_g['scorecard']:.3f} | **{ref['scorecard']:.3f}** | {dev_g['lgbm']:.3f} | **{ref['lgbm']:.3f}** |",
              f"| KS valid | {ks(dev_va['target'], dev_va['p_scorecard']):.3f} | {ks(va['target'], va['p_scorecard']):.3f} | "
              f"{ks(dev_va['target'], dev_va['p_lgbm']):.3f} | {ks(va['target'], va['p_lgbm']):.3f} |",
              f"| Metric ổn định Kaggle (valid) | {gini_stability(by_period(dev_va, dev_va['p_scorecard'], 'WEEK_NUM')):.3f} | {weekly['scorecard']:.3f} | "
              f"{gini_stability(by_period(dev_va, dev_va['p_lgbm'], 'WEEK_NUM')):.3f} | {weekly['lgbm']:.3f} |",
              f"| Slope valid → cách hiệu chỉnh | {dev_cal['calibration']['scorecard']['slope_valid']:.2f} → {dev_cal['calibration']['scorecard']['method']} | "
              f"{cal['calibration']['scorecard']['slope_valid']:.2f} → {cal['calibration']['scorecard']['method']} | "
              f"{dev_cal['calibration']['lgbm']['slope_valid']:.2f} → {dev_cal['calibration']['lgbm']['method']} | "
              f"{cal['calibration']['lgbm']['slope_valid']:.2f} → {cal['calibration']['lgbm']['method']} |",
              f"| Hệ số a (intercept) | {dev_cal['calibration']['scorecard']['a']:+.3f} | {cal['calibration']['scorecard']['a']:+.3f} | "
              f"{dev_cal['calibration']['lgbm']['a']:+.3f} | {cal['calibration']['lgbm']['a']:+.3f} |",
              f"| O/E valid (PD thô) | {oe(dev_va['target'], dev_va['p_scorecard']):.2f} | {oe(va['target'], va['p_scorecard']):.2f} | "
              f"{oe(dev_va['target'], dev_va['p_lgbm']):.2f} | {oe(va['target'], va['p_lgbm']):.2f} |",
              f"| Số cây (best_iter → học lại) | — | — | {dev_meta['lgbm']['best_iter']} → {dev_meta['lgbm']['n_trees']} | "
              f"{meta['lgbm']['best_iter']} → {meta['lgbm']['n_trees']} |",
              f"| Hạng có PD ngoài CI Jeffreys (valid) | {out_ci['dev']['scorecard']} | {out_ci['full']['scorecard']} | "
              f"{out_ci['dev']['lgbm']} | {out_ci['full']['lgbm']} |", "",
              "O/E tính trên PD thô (trước hiệu chỉnh). Mức neo tuần 0–74 đã chứa nhãn valid nên O/E valid không phải bằng chứng PD đúng.", "",
              "## 3. Valid: 80% hồ sơ chưa từng nhìn vs 20% đã nhìn 15 lần (cùng mô hình bản full)", "",
              "| Mô hình | Valid full (CI hồ sơ · CI tuần) | 80% chưa nhìn | 20% đã nhìn |", "|---|---:|---:|---:|"]
    lines += [f"| {m} | {fmt(g[m]['full'])} | {fmt(g[m]['fresh80'])} | {fmt(g[m]['seen20'])} |" for m in ("scorecard", "lgbm")]
    lines += ["", f"Số hồ sơ / vỡ nợ: full {g['lgbm']['full']['n']:,} / {g['lgbm']['full']['n_bad']:,}; "
              f"80% chưa nhìn {g['lgbm']['fresh80']['n']:,} / {g['lgbm']['fresh80']['n_bad']:,}; "
              f"20% đã nhìn {g['lgbm']['seen20']['n']:,} / {g['lgbm']['seen20']['n_bad']:,}.",
              "\"Chưa nhìn\" không hoàn toàn độc lập: cùng giai đoạn tuần 60–74, và mức neo + slope đã dùng nhãn của chúng. "
              "Chỉ Gini (khả năng xếp hạng) trên 80% này là sạch. Đây là kiểm tra nội bộ, không thay OOT.", "",
              "## 4. Cut-off trên valid full (luật duy nhất: điểm scorecard ≥ điểm cut)", "",
              f"- PD hoà vốn {cal['cutoff']['pd_star']:.1%} (giữ nguyên) ⇔ **điểm ≥ {cal['cutoff']['scorecard_score']:.1f}** "
              f"(dev {dev_cal['cutoff']['scorecard_score']:.1f})",
              f"- Tỷ lệ duyệt **{cal['cutoff']['approval_valid']:.1%}** (dev {dev_cal['cutoff']['approval_valid']:.1%}); bad rate duyệt "
              f"{cal['cutoff']['approved_bad_rate']:.2%} · từ chối {cal['cutoff']['rejected_bad_rate']:.2%} "
              f"(dev {dev_cal['cutoff']['approved_bad_rate']:.2%} · {dev_cal['cutoff']['rejected_bad_rate']:.2%})",
              f"- LightGBM ở cùng tỷ lệ duyệt: PD < {cal['cutoff']['lgbm_pd']:.1%} (dev {dev_cal['cutoff']['lgbm_pd']:.1%}); "
              f"vùng thẩm định PD {cal['cutoff']['review_zone_pd'][0]:.1%}–{cal['cutoff']['review_zone_pd'][1]:.1%}", "",
              "## 5. Ngưỡng OOT điền sẵn (`reports/full/oot_ref.json`, khoá trước Bước 9)", "",
              "| Mô hình | ref = Gini valid full | Đạt nếu Gini OOT ≥ | Vàng | Trượt nếu < |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {m} | {ref[m]:.3f} | {0.9 * ref[m]:.3f} | {0.8 * ref[m]:.3f}–{0.9 * ref[m]:.3f} | {0.8 * ref[m]:.3f} |" for m in ref]
    logs = run_logs()
    if len(logs):
        lines += ["", "## 6. Quy mô: thời gian + đỉnh RAM", "", "| Bước | Thời gian | Đỉnh RAM (GB) |", "|---|---:|---:|"]
        lines += [f"| {r.step} | {r.elapsed} | {r.peak_gb} |" for r in logs.itertuples()]
    lines += ["", "## 7. Công khai", "",
              "- `min_child_samples` 200 và `categorical.min_count` 100 là số tuyệt đối: trên 5× dữ liệu, mô hình full "
              "ít bị điều chuẩn hơn và giữ nhiều mức danh mục hơn (`category_levels_dev_vs_full.csv`). Giữ như đã viết, không chỉnh.",
              "- Mức neo bây giờ là tỷ lệ vỡ nợ tuần 0–74 trên 100% hồ sơ.",
              "- Pha A trên full chỉ để chẩn đoán: `phase_a_full_diagnostic.csv`.",
              "- Tỷ lệ vỡ nợ OOT tổng (2,07%, mẫu 20%) đã được đọc ở Bước 2 → `oe_raw` trên OOT không nói gì về chất lượng mô hình.", ""]
    path = rep / "step8b_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- khoá trước Bước 9
    pip = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (rep / "pip_freeze.txt").write_text(pip, encoding="utf-8")
    files = [config_path().resolve(), Path(cfg["paths"]["categorical_map"]), rep / "feature_audit.csv",
             Path(cfg["paths"]["features"]), Path(cfg["paths"]["preds"]), rep / "master_scale.csv", rep / "oot_ref.json",
             rep / "step8b_checks.csv", rep / "pip_freeze.txt"] + \
            [mod / f for f in ("scorecard.pkl", "lgbm_0_59.txt", "lgbm19_0_59.txt", "benchmark_meta.json", "calibration.json")] + \
            [ROOT / s for s in SPECS]
    ok = checks["ok"].all()
    head = (f"Bước 8b khoá lúc {datetime.now():%Y-%m-%d %H:%M:%S} — TRƯỚC khi đọc OOT (Bước 9). "
            f"Kiểm tra dừng: {'tất cả ĐẠT' if ok else 'CÓ HỎNG — không được mở OOT'}")
    (rep / "step8b_freeze.txt").write_text("\n".join([head] + [f"sha256 {p.relative_to(ROOT)}: {sha256(p)}" for p in files]) + "\n",
                                           encoding="utf-8")
    print(path.read_text(encoding="utf-8"))
    if not ok:
        raise SystemExit("CÓ KIỂM TRA DỪNG HỎNG — xem step8b_report.md; dừng, ghi decision log, không mở OOT.")


def main() -> None:
    cfg = _full_cfg()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"seed": seed, "check-data": check_data, "phase-a": phase_a, "report": report}.get(
        cmd, lambda c: (_ for _ in ()).throw(SystemExit("dùng: python -m crs.fullrun [seed|check-data|phase-a|report]")))(cfg)


if __name__ == "__main__":
    main()
