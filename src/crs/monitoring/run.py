"""Bước 10 — giám sát 2 lớp, chạy lại (replay) trên tuần 60–91. Spec: configs/monitoring_spec.yaml; cam kết: decision log #33.

  CRS_CONFIG=configs/config_full.yaml python -m crs.monitoring.run freeze   — tham chiếu từ train (tuần 1–59) + khoá sha256
  CRS_CONFIG=configs/config_full.yaml python -m crs.monitoring.run replay   — kiểm khoá rồi chạy lại tuần 60–91 + báo cáo
Không học lại, không hiệu chỉnh lại, không đổi ngưỡng. Số OOT có nhãn chỉ là số Bước 9 hiển thị lại.
"""
from __future__ import annotations

import json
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
from crs.config import ROOT, config_path  # noqa: E402
from crs.evaluate.metrics import psi  # noqa: E402
from crs.models.calibrate import apply_calibration  # noqa: E402
from crs.monitoring import checks as C  # noqa: E402
from crs.monitoring.oot_x import weekly_missing_oot  # noqa: E402
from crs.oot import _cfg, _git, _last_block, _log, _models, _rel, decile_bins, paths  # noqa: E402
from crs.split import load, view  # noqa: E402

SPEC = ROOT / "configs" / "monitoring_spec.yaml"
CODE = ["src/crs/monitoring/checks.py", "src/crs/monitoring/oot_x.py", "src/crs/monitoring/run.py"]
WINDOWS = [(1, 20), (21, 40), (41, 59)]          # đọc train theo đoạn tuần cho nhẹ RAM


def _paths(cfg: dict) -> dict:
    P = paths(cfg)
    return {**P, "mfreeze": P["rep"] / "monitoring_freeze.txt", "thr": P["rep"] / "monitoring_thresholds.csv",
            "refjson": P["rep"] / "monitoring_reference.json", "report": P["rep"] / "monitoring_report.md",
            "fig": P["rep"] / "figures" / "10_monitoring_timeline.png"}


def _setup(cfg: dict):
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    card, _, meta, cal, clip, placeholder = _models(cfg)
    return spec, card, meta, cal, clip, placeholder


def _approve(score: pd.Series, cal: dict) -> pd.Series:
    return score >= cal["cutoff"]["scorecard_score"]          # luật duy nhất đã khoá ở Bước 8


def frozen_files(cfg: dict) -> list[Path]:
    P = _paths(cfg)
    return [SPEC, P["thr"], P["refjson"], config_path().resolve(), P["mod"] / "calibration.json", P["ref"],
            P["preds_0_74"], P["preds_x"]] + [ROOT / c for c in CODE]


# ---------------------------------------------------------------------------------------------
# Khoá: tham chiếu CHỈ từ train
# ---------------------------------------------------------------------------------------------
def freeze(cfg: dict) -> None:
    P = _paths(cfg)
    spec, _, meta, cal, _, _ = _setup(cfg)
    feats = meta["lgbm"]["features"]
    lo, hi = spec["reference_weeks"]
    wide = pd.concat([C.weekly_missing(load(cfg, "train", columns=feats, week_range=w, with_target=False), feats)
                      for w in WINDOWS]).loc[lo:hi]
    thr = C.missing_thresholds(wide, spec)
    thr.to_csv(P["thr"])
    fires = C.missing_status(wide, thr).query("status != 'xanh'").groupby("status")["WEEK_NUM"].nunique()

    p = pd.read_parquet(P["preds_0_74"], columns=["WEEK_NUM", "score_scorecard"])
    appr = _approve(p["score_scorecard"], cal).groupby(p["WEEK_NUM"]).mean().loc[lo:hi]
    ref = {"reference_weeks": [lo, hi], "n_features": len(feats), "approval_mean": float(appr.mean()),
           "approval_sd": float(appr.std()), "train_weeks_with_missing_warn_or_alert": fires.to_dict(),
           "computed_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
    P["refjson"].write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")

    dirty = _git("status", "--porcelain", "--", "src", "configs")
    lines = [f"=== KHOÁ lúc {datetime.now():%Y-%m-%d %H:%M:%S} — TRƯỚC khi chạy lại tuần 60–91",
             f"git HEAD {_git('rev-parse', 'HEAD')} (code chưa commit: {'có — đối chiếu bằng sha256 dưới đây' if dirty else 'không'})"]
    lines += [f"sha256 {_rel(f)}: {sha256(f)}" for f in frozen_files(cfg)]
    for line in lines:
        _log(P["mfreeze"], line)
    print("\n".join(lines))
    print(f"Tuần train có biến báo thiếu dữ liệu: {fires.to_dict()} · duyệt TB {ref['approval_mean']:.2%}")


def check_freeze(cfg: dict) -> None:
    P = _paths(cfg)
    if not P["mfreeze"].exists():
        raise SystemExit("Chưa khoá: chạy `make monitor-freeze` trước")
    frozen = _last_block(P["mfreeze"].read_text(encoding="utf-8"))
    bad = [_rel(f) for f in frozen_files(cfg) if frozen.get(_rel(f)) != sha256(f)]
    if bad:
        raise SystemExit(f"File đổi sau khi khoá: {bad} → không chạy lại; khoá lại phải ghi decision log")


# ---------------------------------------------------------------------------------------------
# Chạy lại tuần 60–91
# ---------------------------------------------------------------------------------------------
def _bins_19(cfg: dict, card, placeholder: list[str], split: str) -> pd.DataFrame:
    """Bin scorecard của 19 biến (chỉ X) — giống oot.stability."""
    feats = list(card.binning_process_.variable_names)
    X = apply_placeholder(load(cfg, split, columns=feats, with_target=False), placeholder)
    tb = card.binning_process_.transform(view(X, feats), metric="bins").astype(str)
    tb["date_decision"] = X["date_decision"].to_numpy()
    return tb


def replay(cfg: dict) -> None:
    check_freeze(cfg)
    P = _paths(cfg)
    spec, card, meta, cal, clip, placeholder = _setup(cfg)
    feats, ref = meta["lgbm"]["features"], json.loads(P["refjson"].read_text(encoding="utf-8"))
    thr = pd.read_csv(P["thr"], index_col="feature")
    warn, alert = cfg["monitoring"]["psi_warn"], cfg["monitoring"]["psi_alert"]
    a, b = spec["approval"]["amber_pp"], spec["approval"]["red_pp"]

    # A1. thiếu dữ liệu: valid qua load (chỉ X), OOT qua oot_x (chỉ X, đã đóng Bước 9)
    wide = pd.concat([C.weekly_missing(load(cfg, "valid", columns=feats, with_target=False), feats),
                      weekly_missing_oot(cfg, feats)])
    miss = C.missing_status(wide, thr)
    flags = miss.query("status != 'xanh'")
    flags.to_csv(P["rep"] / "monitoring_missing_flags.csv", index=False)

    # A2. tuần: duyệt + PSI điểm (tham chiếu train 0–59, như Bước 9)
    p74 = pd.read_parquet(P["preds_0_74"], columns=["WEEK_NUM", "split", "score_scorecard", "p_lgbm"])
    px = pd.read_parquet(P["preds_x"], columns=["WEEK_NUM", "score_scorecard", "p_lgbm"]).assign(split="oot")
    s = pd.concat([p74, px], ignore_index=True)
    tr = s[s["split"] == "train"]
    wk = pd.DataFrame({"n": s.groupby("WEEK_NUM").size(), "approval": _approve(s["score_scorecard"], cal).groupby(s["WEEK_NUM"]).mean()})
    for m, col in (("scorecard", "score_scorecard"), ("lgbm", "p_lgbm")):
        ref_b = decile_bins(tr[col].to_numpy(), tr[col].to_numpy())
        wk[f"psi_{m}"] = C.weekly_psi(ref_b, decile_bins(tr[col].to_numpy(), s[col].to_numpy()), s["WEEK_NUM"].to_numpy())
        wk[f"psi_{m}_status"] = wk[f"psi_{m}"].map(lambda x: C.psi_status(x, warn, alert))
    wk["approval_status"] = wk["approval"].map(lambda x: C.band_status(x, ref["approval_mean"], a, b))
    cnt = flags.groupby(["WEEK_NUM", "status"]).size().unstack(fill_value=0).reindex(columns=["vàng", "đỏ"], fill_value=0)
    wk = wk.join(cnt.rename(columns={"vàng": "n_missing_amber", "đỏ": "n_missing_red"}))
    cols, rep = ["n_missing_amber", "n_missing_red"], wk.index >= spec["replay_weeks"][0]
    wk.loc[rep, cols] = wk.loc[rep, cols].fillna(0)            # tuần replay không có cờ = 0; tuần < 60 không tính → để trống
    wk["phase"] = pd.cut(wk.index, [-1, 0, 59, 74, 91], labels=["tuần 0", "tham chiếu", "valid", "OOT"]).astype(str)
    wk = wk.reset_index()
    wk.to_csv(P["rep"] / "monitoring_weekly.csv", index=False)

    # A3. CSI 19 biến theo tháng (tham chiếu train 0–59)
    tb = _bins_19(cfg, card, placeholder, "train")
    vb = _bins_19(cfg, card, placeholder, "valid")
    ob = pd.read_parquet(P["preds_x"], columns=["date_decision"] + [f"bin_{f}" for f in card.binning_process_.variable_names])
    ob.columns = ["date_decision"] + list(card.binning_process_.variable_names)
    cur = pd.concat([vb, ob], ignore_index=True)
    month = pd.to_datetime(cur["date_decision"]).dt.to_period("M").astype(str)
    csi = pd.DataFrame([{"month": mo, "feature": f, "csi": psi(tb[f], x[f])}
                        for mo, x in cur.groupby(month) for f in card.binning_process_.variable_names])
    csi["status"] = csi["csi"].map(lambda x: C.psi_status(x, warn, alert))
    full = C.complete_months(pd.concat([tb["date_decision"], cur["date_decision"]]))
    csi.loc[~csi["month"].isin(full), "status"] += " (tháng thiếu ngày)"

    # B. hiệu quả theo tháng (valid + OOT; OOT = số Bước 9 hiển thị lại)
    v = pd.read_parquet(P["preds_0_74"]).query("split == 'valid'").assign(phase="valid")
    o = pd.read_parquet(P["preds"], columns=list(v.columns.drop(["split", "phase"]))).assign(phase="OOT")
    d = pd.concat([v.drop(columns="split"), o], ignore_index=True)
    for m in ("scorecard", "lgbm"):
        c = cal["calibration"][m]
        d[f"pdprod_{m}"] = apply_calibration(d[f"p_{m}"], c["a"], c["b"], clip)
    ref_json = json.loads(P["ref"].read_text(encoding="utf-8"))["models"]
    low = {m: ref_json[m]["monthly_amber_if_lt"] for m in ("scorecard", "lgbm")}
    perf = C.monthly_performance(d, {m: (f"p_{m}", f"pdprod_{m}") for m in ("scorecard", "lgbm")}, low, spec,
                                 C.complete_months(d["date_decision"]))
    perf.loc[perf["phase"].str.contains("OOT") & ~perf["recommendation"].isin(["không xét", "không đủ dữ liệu"]),
             "recommendation"] += " — CHỜ (OOT: số Bước 9, không hành động)"
    mcsi = csi.sort_values("csi", ascending=False).groupby("month").first()
    perf = perf.join(mcsi.rename(columns={"feature": "csi_max_feature", "csi": "csi_max", "status": "csi_status"}), on="month")
    perf.to_csv(P["rep"] / "monitoring_monthly.csv", index=False)

    plot(wk, flags, P["fig"], ref, a, b, warn, alert)
    write_report(P, spec, ref, wk, flags, perf, csi)
    _log(P["mfreeze"], f"replay lúc {datetime.now():%Y-%m-%d %H:%M:%S}: sha256 {_rel(P['report'])}: {sha256(P['report'])}")
    print(P["report"].read_text(encoding="utf-8"))


def plot(wk: pd.DataFrame, flags: pd.DataFrame, path: Path, ref: dict, a: float, b: float, warn: float, alert: float) -> None:
    w = wk[wk["WEEK_NUM"] >= 1]
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for x in ax:
        x.axvspan(59.5, 74.5, color="tab:blue", alpha=0.07, label="valid")
        x.axvspan(74.5, 91.5, color="tab:orange", alpha=0.08, label="OOT (replay)")
    ax[0].plot(w["WEEK_NUM"], w["psi_scorecard"], "o-", ms=3, label="PSI điểm scorecard")
    ax[0].plot(w["WEEK_NUM"], w["psi_lgbm"], "s-", ms=3, label="PSI điểm LightGBM")
    ax[0].axhline(warn, color="orange", ls="--", lw=1)
    ax[0].axhline(alert, color="red", ls="--", lw=1)
    ax[0].set_ylabel("PSI theo tuần")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].plot(w["WEEK_NUM"], w["approval"], "o-", ms=3, color="tab:green")
    for k, c in ((a, "orange"), (b, "red")):
        ax[1].axhline(ref["approval_mean"] + k, color=c, ls="--", lw=1)
        ax[1].axhline(ref["approval_mean"] - k, color=c, ls="--", lw=1)
    ax[1].set_ylabel("Tỷ lệ duyệt")
    r = flags.groupby(["WEEK_NUM", "status"]).size().unstack(fill_value=0).reindex(columns=["vàng", "đỏ"], fill_value=0)
    ax[2].bar(r.index, r["vàng"], color="orange", label="biến vàng")
    ax[2].bar(r.index, r["đỏ"], bottom=r["vàng"], color="red", label="biến đỏ")
    ax[2].set_ylabel("Số biến báo thiếu dữ liệu")
    ax[2].set_xlabel("Tuần (WEEK_NUM)")
    ax[2].legend(fontsize=8, loc="upper left")
    fig.suptitle("Bước 10 — chạy lại giám sát với ngưỡng khoá từ train (tuần 1–59)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _onsets(flags: pd.DataFrame) -> pd.DataFrame:
    """Mỗi biến báo đỏ: tuần đầu tiên, số tuần đỏ, tỷ lệ thiếu cao nhất."""
    red = flags[flags["status"] == "đỏ"]
    far = red.loc[red["delta"].abs().groupby(red["feature"]).idxmax()].set_index("feature")["rate"]   # tuần lệch xa μ nhất
    return red.groupby("feature").agg(first_week=("WEEK_NUM", "min"), last_week=("WEEK_NUM", "max"),
                                      n_weeks=("WEEK_NUM", "nunique"), mu=("mu", "first")) \
              .assign(far_rate=far).sort_values(["first_week", "feature"])


def _bursts(flags: pd.DataFrame, min_flags: int = 50) -> list[str]:
    """Tuần có ≥ min_flags biến vàng: nhóm tiền tố nhiều nhất + chiều lệch (nhiều biến cùng một nguyên nhân)."""
    amb = flags[flags["status"] == "vàng"]
    out = []
    for w, x in amb.groupby("WEEK_NUM"):
        if len(x) >= min_flags:
            fam = x["feature"].str.split("_").str[0].value_counts()
            out.append(f"tuần {w}: {len(x)} biến, {fam.iloc[0]} biến `{fam.index[0]}_*`, lệch trung vị {x['delta'].median():+.1%}")
    return out


def write_report(P, spec, ref, wk, flags, perf, csi) -> None:
    rep = wk[wk["WEEK_NUM"] >= 60]
    on = _onsets(flags)
    L = ["# Bước 10 — Giám sát: chạy lại (replay) tuần 60–91 với ngưỡng khoá từ train", "",
         "> Ngưỡng: `configs/monitoring_spec.yaml`, tham chiếu tuần 1–59, khoá trong `reports/full/monitoring_freeze.txt` "
         "TRƯỚC khi chạy lại. k = 4/6 chọn sau khi xem tổng hợp X tuần 0–74 (không nhãn). Sự cố FPD đã biết từ Bước 2 → "
         "đây là **tái hiện**, không phải phát hiện. Số OOT có nhãn = số Bước 9, không phải bằng chứng mới.", "",
         "## Lớp A — không cần nhãn (theo tuần)", "",
         f"Tham chiếu (train 1–59): duyệt trung bình {ref['approval_mean']:.2%}; tuần train có biến báo thiếu dữ liệu: "
         f"{ref['train_weeks_with_missing_warn_or_alert']} (trên 59 tuần — tỷ lệ báo nhầm kỳ vọng).", "",
         "| Chỉ số | Tuần valid 60–74 không xanh | Tuần OOT 75–91 không xanh | Giá trị lớn nhất |", "|---|---:|---:|---:|"]
    for col, name, fmt in (("psi_scorecard", "PSI điểm scorecard", "{:.3f}"), ("psi_lgbm", "PSI điểm LightGBM", "{:.3f}"),
                           ("approval", "Tỷ lệ duyệt", "{:.1%}")):
        st = rep[f"{col}_status"]
        L.append(f"| {name} | {int(((st != 'xanh') & (rep.WEEK_NUM <= 74)).sum())} | "
                 f"{int(((st != 'xanh') & (rep.WEEK_NUM >= 75)).sum())} | {fmt.format(rep[col].max())} |")
    L += ["", f"**Biến báo đỏ vì thiếu dữ liệu** ({len(on)} biến; đầy đủ ở `monitoring_missing_flags.csv`):", "",
          "| Biến | Tuần đầu | Tuần cuối | Số tuần đỏ | Thiếu ở train (μ) | Tuần lệch xa nhất |", "|---|---:|---:|---:|---:|---:|"]
    L += [f"| `{f}` | {int(r.first_week)} | {int(r.last_week)} | {int(r.n_weeks)} | {r.mu:.1%} | {r.far_rate:.1%} |"
          for f, r in on.iterrows()]
    L += ["", "**Đợt nhiều biến vàng cùng lúc** (thường chung một nguyên nhân — đọc theo nhóm, không theo từng biến):", ""]
    L += [f"- {b}" for b in _bursts(flags)] or ["- không có"]
    top = csi.sort_values("csi", ascending=False).head(5)
    L += ["", "**CSI 19 biến scorecard theo tháng** — cao nhất: " +
          "; ".join(f"`{r.feature}` {r.month} {r.csi:.3f} ({r.status})" for r in top.itertuples()), "",
          "## Lớp B — có nhãn (theo tháng; O/E chỉ tạm tính)", "",
          "| Tháng | Giai đoạn | Mô hình | Vỡ nợ | Gini | Trạng thái | O/E (tạm tính) | Khuyến nghị |", "|---|---|---|---:|---:|---|---:|---|"]
    L += [f"| {r.month} | {r.phase} | {r.model} | {r.n_bad:,} | {r.gini:.3f} | {r.gini_status} | {r.oe:.2f} | {r.recommendation} |"
          for r in perf.itertuples()]
    L += ["", "## Bảng quyết định (chỉ là khuyến nghị cho hội đồng; cần 2 tháng liên tiếp)", "",
          "| | O/E trong [0,8; 1,2] | O/E ngoài |", "|---|---|---|",
          f"| **Gini ổn** | {spec['decision']['table']['gini_ok_oe_ok']} | {spec['decision']['table']['gini_ok_oe_high']}. "
          f"{spec['decision']['table']['gini_ok_oe_low']} |",
          f"| **Gini thấp (< 0,75·ref)** | {spec['decision']['table']['gini_low_oe_ok']} | {spec['decision']['table']['gini_low_oe_off']} |",
          "", "O/E chưa bao giờ kích hoạt hành động: không có ngày vỡ nợ → không biết khi nào nhãn chín (`maturity_months: null`). "
          "Đổi champion sang LightGBM (khuyến nghị Bước 9): chạy song song (shadow) — LightGBM chấm mọi hồ sơ nhưng scorecard "
          "vẫn quyết định — cho tới khi có nhãn chín; báo cáo này đã có cột LightGBM để theo dõi.", "",
          "Hình: `reports/full/figures/10_monitoring_timeline.png`."]
    P["report"].write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    cfg = _cfg()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("freeze", "replay"):
        raise SystemExit("dùng: python -m crs.monitoring.run freeze|replay")
    (freeze if cmd == "freeze" else replay)(cfg)


if __name__ == "__main__":
    main()
