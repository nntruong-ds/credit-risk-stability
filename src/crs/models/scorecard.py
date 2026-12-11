"""Bước 6 — Champion: scorecard WoE + hồi quy logistic (optbinning).

Chạy:  python -m crs.models.scorecard        (hoặc `make scorecard`)
       python -m crs.models.scorecard refit  (bản v2: KHÔNG chọn lại biến — dùng đúng spec đã khoá, chỉ học lại
                                              binning + hệ số trên dữ liệu mới; kiểm hash spec trước)
Quy trình (chốt sau thảo luận 3 vai + red team, xem huong_dan_du_an_1.md PHẦN G):
  1. CHỌN trên train: binning + lọc học trên tuần 0–44, kiểm trên tuần 45–59 (cùng cửa sổ với Bước 5)
     IV ≥ 0,02 → ổn định (không đảo chiều, IV không tụt quá nửa) → tương quan WoE < 0,7 → forward selection
  2. KHOÁ danh sách biến: configs/scorecard_spec.json + sha256 (trước khi đọc valid)
  3. HỌC LẠI binning + hệ số trên tuần 0–59 với danh sách đã khoá; mọi hệ số phải âm, VIF < 5
  4. ĐỌC VALID ĐÚNG 1 LẦN: Gini + CI, Gini theo tháng, kiểm đảo chiều WoE theo quy tắc viết sẵn
Đầu ra: reports/scorecard_{iv,selection_log,curve,table,report}.*, configs/scorecard_spec.json,
        reports/scorecard_freeze.txt, models/scorecard.pkl
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from optbinning import BinningProcess, Scorecard
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from crs.audit.leakage import apply_placeholder
from crs.config import ROOT, load_config, sample_note, set_seed
from crs.evaluate.metrics import bootstrap_ci, by_period, gini, month_of, oe
from crs.split import load

SPEC_PATH = ROOT / "configs" / "scorecard_spec.json"
FIT_WEEKS, CHECK_WEEKS = (0, 44), (45, 59)      # cửa sổ chọn biến trong train (giống B3 của Bước 5)
EXCLUDED_PATTERNS = ("sex_738L", "gender_992L")  # chốt an toàn: thuộc tính được bảo vệ không bao giờ vào scorecard


# ---------------------------------------------------------------------------------------------
# Các khối nhỏ — hàm thuần, test được trên dữ liệu giả
# ---------------------------------------------------------------------------------------------
def candidate_features(audit: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Biến ứng viên = action 'keep' của Bước 5. Trả về (tất cả, biến danh mục, cột cần đổi a55475b1 → NaN)."""
    keep = audit[audit["action"] == "keep"]
    feats = [c for c in keep["feature"] if not any(p in c for p in EXCLUDED_PATTERNS)]
    cats = keep.loc[keep["dtype"] == "VARCHAR", "feature"].tolist()
    placeholder = audit.loc[audit["placeholder_to_nan"], "feature"].tolist()
    return feats, [c for c in cats if c in feats], placeholder


def make_binning(feats: list[str], cats: list[str], sc: dict) -> BinningProcess:
    """optbinning chỉ coi là danh mục khi được khai báo trong categorical_variables;
    monotonic_trend phải truyền cho TỪNG biến số qua binning_fit_params."""
    trend = {v: {"monotonic_trend": sc["monotonic_trend"]} for v in feats if v not in cats}
    return BinningProcess(feats, categorical_variables=cats, min_prebin_size=sc["min_bin_size"],
                          min_bin_size=sc["min_bin_size"], max_n_prebins=sc["max_n_prebins"],
                          binning_fit_params=trend, n_jobs=sc["n_jobs"])


def iv_table(bp: BinningProcess) -> pd.DataFrame:
    s = bp.summary()[["name", "dtype", "n_bins", "iv"]].copy()
    s["iv"] = s["iv"].astype(float)
    return s.sort_values("iv", ascending=False).reset_index(drop=True)


def _iv(bad: pd.Series, n: pd.Series) -> float:
    b, g = bad / bad.sum(), (n - bad) / (n - bad).sum()
    ok = (b > 0) & (g > 0)
    return float(((g - b) * np.log(g / b))[ok].sum())


def bin_stability(bins: pd.DataFrame, y: np.ndarray, a: np.ndarray, b: np.ndarray, min_bad: int) -> pd.DataFrame:
    """Giữ nguyên bin, so hai giai đoạn a và b: bad rate từng bin có cùng thứ tự không, IV có giữ được không.

    flip  = Spearman giữa bad rate của hai giai đoạn < 0 (chỉ xét bin có ≥ min_bad ca vỡ nợ ở CẢ hai bên)
    ratio = IV(b) / IV(a)
    psi   = độ dịch phân bố hồ sơ giữa các bin (bắt được kiểu đổi bảng mã, xem decision log #19)
    """
    rows = []
    for v in bins.columns:
        g = pd.DataFrame({"bin": bins[v].astype(str).to_numpy(), "y": y})
        ra = g[a].groupby("bin")["y"].agg(["sum", "count"])
        rb = g[b].groupby("bin")["y"].agg(["sum", "count"])
        j = ra.join(rb, lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j["sum_a"] >= min_bad) & (j["sum_b"] >= min_bad)]
        rho = (j["sum_a"] / j["count_a"]).corr(j["sum_b"] / j["count_b"], method="spearman") if len(j) >= 2 else np.nan
        iv_a, iv_b = _iv(ra["sum"], ra["count"]), _iv(rb["sum"], rb["count"])
        share = pd.concat([ra["count"] / ra["count"].sum(), rb["count"] / rb["count"].sum()], axis=1).fillna(0).clip(lower=1e-4)
        psi = float(((share.iloc[:, 1] - share.iloc[:, 0]) * np.log(share.iloc[:, 1] / share.iloc[:, 0])).sum())
        rows.append({"feature": v, "n_bins_compared": len(j), "spearman": rho, "flip": bool(rho < 0),
                     "iv_a": iv_a, "iv_b": iv_b, "iv_ratio": iv_b / iv_a if iv_a > 0 else np.nan, "psi": psi})
    return pd.DataFrame(rows)


def corr_filter(woe: pd.DataFrame, order: list[str], corr_max: float) -> tuple[list[str], dict[str, str]]:
    """Đi theo thứ tự IV giảm dần; bỏ biến tương quan (trên WoE) ≥ corr_max với một biến đã giữ."""
    c = woe[order].corr().abs()
    kept, dropped = [], {}
    for v in order:
        hit = next((u for u in kept if c.loc[v, u] >= corr_max), None)
        if hit:
            dropped[v] = f"tương quan WoE {c.loc[v, hit]:.2f} với {hit}"
        else:
            kept.append(v)
    return kept, dropped


def _lr() -> LogisticRegression:
    return LogisticRegression(penalty=None, max_iter=1000)


def forward_select(Xf: np.ndarray, yf: np.ndarray, Xt: np.ndarray, yt: np.ndarray,
                   names: list[str], max_steps: int) -> pd.DataFrame:
    """Mỗi bước thêm biến làm log-loss trên phần HỌC (tuần 0–44) giảm nhiều nhất; ghi Gini trên phần KIỂM (45–59)."""
    chosen, rows = [], []
    for step in range(min(max_steps, len(names))):
        best = min((j for j in range(len(names)) if j not in chosen),
                   key=lambda j: log_loss(yf, _lr().fit(Xf[:, chosen + [j]], yf).predict_proba(Xf[:, chosen + [j]])[:, 1]))
        chosen.append(best)
        m = _lr().fit(Xf[:, chosen], yf)
        rows.append({"k": step + 1, "added": names[best], "gini_check": gini(yt, m.predict_proba(Xt[:, chosen])[:, 1]),
                     "n_pos_coef": int((m.coef_ >= 0).sum())})
    return pd.DataFrame(rows)


def choose_k(curve: pd.DataFrame, tol: float) -> int:
    """K nhỏ nhất có Gini kiểm ≥ đỉnh − tol (ưu tiên scorecard gọn)."""
    return int(curve.loc[curve["gini_check"] >= curve["gini_check"].max() - tol, "k"].min())


def vif(X: pd.DataFrame) -> pd.Series:
    """VIF = đường chéo của nghịch đảo ma trận tương quan."""
    return pd.Series(np.diag(np.linalg.inv(np.corrcoef(X.to_numpy(float), rowvar=False))), index=X.columns)


def build_scorecard(feats: list[str], cats: list[str], sc: dict) -> Scorecard:
    return Scorecard(binning_process=make_binning(feats, cats, sc), estimator=_lr(),
                     scaling_method="pdo_odds",
                     scaling_method_params={"pdo": sc["pdo"], "odds": sc["base_odds"], "scorecard_points": sc["base_score"]},
                     rounding=True)


def fit_scorecard(X: pd.DataFrame, y: np.ndarray, feats: list[str], cats: list[str], sc: dict
                  ) -> tuple[Scorecard, dict[str, str]]:
    """Học scorecard; nếu có hệ số ≥ 0 (sai dấu — WoE của optbinning là ln(%tốt/%xấu) nên hệ số đúng phải âm)
    thì bỏ biến có hệ số dương lớn nhất và học lại. Không ép dấu."""
    feats, dropped = list(feats), {}
    while True:
        card = build_scorecard(feats, [c for c in cats if c in feats], sc)
        card.fit(X[feats], y, metric_missing=sc["metric_missing"])
        coef = pd.Series(card.estimator_.coef_.ravel(), index=feats)
        if (coef < 0).all():
            return card, dropped
        worst = coef.idxmax()
        dropped[worst] = f"hệ số sai dấu ({coef[worst]:+.3f}) khi học lại trên tuần 0–59"
        feats.remove(worst)


def points_table(card: Scorecard) -> pd.DataFrame:
    """Bảng điểm (biến – bin – điểm), bỏ dòng 'Special' rỗng; Bin của biến danh mục là mảng → ép chuỗi."""
    t = card.table(style="detailed")
    t = t[~((t["Bin"].astype(str) == "Special") & (t["Count"] == 0))].copy()
    t["Bin"] = t["Bin"].astype(str)
    return t


def reason_reference(card: Scorecard, X_train: pd.DataFrame, method: str = "mean") -> pd.Series:
    """Mốc so sánh cho lý do từ chối, tính trên TRAIN.
    'max'  = điểm cao nhất của biến (cách 'maximum points'): biến có bin tốt nhất hiếm sẽ thành lý do của hầu hết mọi người.
    'mean' = điểm trung bình của quần thể train: lý do = chỗ hồ sơ KÉM HƠN khách hàng điển hình."""
    if method == "max":
        t = points_table(card)
        return t[t["Count"] > 0].groupby("Variable")["Points"].max()
    return card.transform(X_train).mean()


def reason_codes(card: Scorecard, X: pd.DataFrame, reference: pd.Series, k: int = 3, min_loss: float = 5.0) -> pd.DataFrame:
    """Lý do từ chối: điểm MẤT của mỗi biến = điểm mốc (reference) − điểm hồ sơ nhận được.
    Lấy k biến mất nhiều nhất, bỏ biến mất < min_loss điểm. Hồ sơ thiếu dữ liệu → 'Không có thông tin về X'."""
    pts = card.transform(X)
    loss = reference[pts.columns].to_numpy() - pts.to_numpy()
    out = []
    for i in range(len(X)):
        order = np.argsort(-loss[i], kind="stable")
        codes = []
        for j in order[:k]:
            if loss[i, j] < min_loss:
                break
            v = pts.columns[j]
            codes.append(f"Không có thông tin về {v}" if pd.isna(X.iloc[i][v]) else v)
        out.append(codes + [None] * (k - len(codes)))
    return pd.DataFrame(out, columns=[f"reason_{i + 1}" for i in range(k)], index=X.index)


def point_share(card: Scorecard) -> pd.Series:
    """Tỷ trọng biên độ điểm (max − min) của từng biến trong tổng biên độ — > 30% là phụ thuộc quá nhiều vào 1 biến."""
    t = points_table(card)
    rng = t[t["Count"] > 0].groupby("Variable")["Points"].agg(lambda s: s.max() - s.min())
    return (rng / rng.sum()).sort_values(ascending=False)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Quy trình đầy đủ
# ---------------------------------------------------------------------------------------------
def select(cfg: dict, train: pd.DataFrame, feats: list[str], cats: list[str]) -> dict:
    """Bước 1: mọi lựa chọn chỉ dùng tuần 0–44 (học) và 45–59 (kiểm) của train."""
    sc = cfg["scorecard"]
    w, y = train["WEEK_NUM"].to_numpy(), train["target"].to_numpy().astype(int)
    fit, chk = (w >= FIT_WEEKS[0]) & (w <= FIT_WEEKS[1]), (w >= CHECK_WEEKS[0]) & (w <= CHECK_WEEKS[1])

    # độ phủ thật trên phần học (sau khi a55475b1 → NaN): < min_bin_size thì không dựng nổi một bin có dữ liệu
    cover = train.loc[fit, feats].notna().mean()
    log = {v: ("độ phủ", f"chỉ {c:.1%} hồ sơ tuần 0–44 có dữ liệu thật") for v, c in cover.items() if c < sc["min_bin_size"]}
    feats = [v for v in feats if v not in log]
    cats = [c for c in cats if c in feats]

    bp = make_binning(feats, cats, sc).fit(train.loc[fit, feats], y[fit])
    iv = iv_table(bp)
    log.update({r.name: ("iv", f"IV {r.iv:.3f} < {sc['iv_min']}") for r in iv.itertuples() if r.iv < sc["iv_min"]})
    cand = iv.loc[iv["iv"] >= sc["iv_min"], "name"].tolist()

    bins = bp.transform(train[feats], metric="bins")[cand]   # transform cần đủ mọi biến đã fit
    stab = bin_stability(bins, y, fit, chk, sc["stability_min_bad"])
    for r in stab.itertuples():
        if r.flip:
            log[r.feature] = ("ổn định", f"đảo thứ tự bad rate giữa 0–44 và 45–59 (Spearman {r.spearman:.2f})")
        elif r.iv_ratio < sc["stability_iv_ratio"]:
            log[r.feature] = ("ổn định", f"IV tụt từ {r.iv_a:.3f} xuống {r.iv_b:.3f}")
        elif r.psi > sc["stability_psi_max"]:
            log[r.feature] = ("ổn định", f"phân bố bin dịch mạnh, PSI {r.psi:.2f}")
    cand = [c for c in cand if c not in log]

    woe = bp.transform(train[feats], metric="woe", metric_missing=sc["metric_missing"])[cand].astype(np.float64)
    cand, corr_drop = corr_filter(woe.loc[fit], cand, sc["corr_max"])
    log.update({v: ("tương quan", why) for v, why in corr_drop.items()})

    curve = forward_select(woe.loc[fit, cand].to_numpy(), y[fit], woe.loc[chk, cand].to_numpy(), y[chk],
                           cand, sc["forward_max_steps"])
    k = choose_k(curve, sc["k_tolerance"])
    chosen = curve["added"].head(k).tolist()
    for r in curve.itertuples():
        log.setdefault(r.added, ("forward", f"bước {r.k}, Gini kiểm {r.gini_check:.3f}"
                                 + (" → CHỌN" if r.k <= k else " → không chọn (vượt K)")))
    log.update({v: ("forward", "không được forward selection chọn") for v in cand if v not in set(curve["added"])})

    # CI cho đỉnh và cho K được chọn (để báo cáo khoảng cách có ý nghĩa không)
    for kk in {k, int(curve.loc[curve["gini_check"].idxmax(), "k"])}:
        cols = curve["added"].head(kk).tolist()
        p = _lr().fit(woe.loc[fit, cols], y[fit]).predict_proba(woe.loc[chk, cols])[:, 1]
        lo, hi = bootstrap_ci(y[chk], p, n=cfg["evaluation"]["bootstrap_iters"])
        curve.loc[curve["k"] == kk, ["ci_lo", "ci_hi"]] = lo, hi

    sel_log = pd.DataFrame([{"feature": f, "stage": s, "reason": r} for f, (s, r) in log.items()])
    return {"iv": iv, "stability": stab, "curve": curve, "k": k, "chosen": chosen, "log": sel_log}


def freeze_spec(cfg: dict, chosen: list[str], cats: list[str], reports: Path) -> str:
    """Bước 2: khoá danh sách biến + tham số TRƯỚC khi đọc valid; sha256 + thời điểm vào scorecard_freeze.txt."""
    spec = {"features": chosen, "categorical": [c for c in cats if c in chosen],
            "scorecard_params": cfg["scorecard"], "fit_weeks_final": [0, 59],
            "valid_flip_rule": "Spearman bad rate theo bin (bin ≥ stability_min_bad ca vỡ nợ ở cả hai bên) < 0; "
                               "1–2 biến đảo → bỏ, học lại 1 lần, ghi 'có dùng để chọn'; ≥ 3 biến → dừng, ghi Hạn chế"}
    SPEC_PATH.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    line = f"Spec scorecard chốt lúc {datetime.now():%Y-%m-%d %H:%M:%S} — trước khi đọc valid\nsha256 {SPEC_PATH.name}: {sha256(SPEC_PATH)}\n"
    (reports / "scorecard_freeze.txt").write_text(line, encoding="utf-8")
    return line


def valid_check(cfg: dict, card: Scorecard, train: pd.DataFrame, valid: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Bước 4 (đọc valid): đảo chiều WoE giữa train (0–59) và valid trên CÙNG bin của mô hình cuối."""
    both = pd.concat([train[feats], valid[feats]], ignore_index=True)
    y = np.r_[train["target"].to_numpy(), valid["target"].to_numpy()].astype(int)
    is_train = np.r_[np.ones(len(train), bool), np.zeros(len(valid), bool)]
    bins = card.binning_process_.transform(both, metric="bins")
    return bin_stability(bins, y, is_train, ~is_train, cfg["scorecard"]["stability_min_bad"])


def frozen_selection(reports: Path) -> tuple[dict, str]:
    """Bản v2: đọc lại spec đã khoá + kết quả chọn biến cũ (không chọn lại). Hash spec phải khớp file khoá."""
    freeze = reports / "scorecard_freeze.txt"
    text = freeze.read_text(encoding="utf-8")
    if f"sha256 {SPEC_PATH.name}: {sha256(SPEC_PATH)}" not in text:
        raise SystemExit("scorecard_spec.json đã thay đổi sau khi khoá — không học lại theo spec này.")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    sel = {"iv": pd.read_csv(reports / "scorecard_iv.csv"), "log": pd.read_csv(reports / "scorecard_selection_log.csv"),
           "curve": pd.read_csv(reports / "scorecard_curve.csv"), "k": len(spec["features"]), "chosen": spec["features"]}
    line = f"Học lại (v2, dữ liệu point-in-time) lúc {datetime.now():%Y-%m-%d %H:%M:%S}: spec giữ nguyên, hash khớp\n"
    with freeze.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return sel, text + line


def run(cfg: dict, refit_frozen: bool = False) -> dict:
    set_seed(cfg["seed"])
    warnings.filterwarnings("ignore", category=UserWarning)
    sc, reports = cfg["scorecard"], Path(cfg["paths"]["reports"])
    audit = pd.read_csv(reports / "feature_audit.csv")
    feats, cats, placeholder = candidate_features(audit)

    if refit_frozen:
        sel, freeze = frozen_selection(reports)
        missing = [f for f in sel["chosen"] if f not in feats]
        if missing:
            raise SystemExit(f"Biến trong spec không còn sau audit v2: {missing} — dừng, ghi decision log.")
        feats = sel["chosen"]                      # chỉ đọc 19 biến (bản full: đỡ ~1,3 GB RAM)
        train = apply_placeholder(load(cfg, "train", columns=feats), placeholder)
    else:
        train = apply_placeholder(load(cfg, "train", columns=feats), placeholder)
        sel = select(cfg, train, feats, cats)
        freeze = freeze_spec(cfg, sel["chosen"], cats, reports)

    y_tr = train["target"].to_numpy().astype(int)
    card, sign_drop = fit_scorecard(train, y_tr, sel["chosen"], cats, sc)
    final = list(card.binning_process_.variable_names)
    v = vif(card.binning_process_.transform(train[final], metric="woe", metric_missing=sc["metric_missing"]))

    # ---- đọc valid đúng 1 lần (ghi vào reports/valid_usage_log.md)
    valid = apply_placeholder(load(cfg, "valid", columns=feats), placeholder)
    flips = valid_check(cfg, card, train, valid, final)
    flipped = flips.loc[flips["flip"], "feature"].tolist()
    used_valid_to_choose = False
    # Bước 8b (decision log #28): 1–2 biến đảo chiều → GIỮ, công khai (bỏ biến = chọn lại trên valid); ≥ 3 → dừng
    if sc.get("valid_flip_action") == "keep" and len(flipped) >= 3:
        raise SystemExit(f"{len(flipped)} biến đảo chiều WoE trên valid: {flipped} — dừng (kiểm tra dừng #4), ghi decision log.")
    if 1 <= len(flipped) <= 2 and sc.get("valid_flip_action", "drop") == "drop":
        final = [f for f in final if f not in flipped]
        card, more = fit_scorecard(train, y_tr, final, cats, sc)
        sign_drop.update(more)
        final = list(card.binning_process_.variable_names)
        used_valid_to_choose = True

    p_tr, p_va = card.predict_proba(train[final])[:, 1], card.predict_proba(valid[final])[:, 1]
    n_boot = cfg["evaluation"]["bootstrap_iters"]
    res = {"refit_frozen": refit_frozen, "sel": sel, "freeze": freeze, "card": card, "final": final, "sign_drop": sign_drop, "vif": v,
           "flips": flips, "flipped": flipped, "used_valid_to_choose": used_valid_to_choose,
           "gini_train": gini(y_tr, p_tr), "ci_train": bootstrap_ci(y_tr, p_tr, n=n_boot),
           "gini_valid": gini(valid["target"], p_va), "ci_valid": bootstrap_ci(valid["target"], p_va, n=n_boot),
           "oe_valid": oe(valid["target"], p_va), "oe_train": oe(y_tr, p_tr),
           "gini_rounded_valid": gini(valid["target"], -card.score(valid[final])),
           "monthly": pd.concat([by_period(d.assign(month=month_of(d)), p, "month").assign(split=s)
                                 for s, d, p in (("train", train, p_tr), ("valid", valid, p_va))]),
           "share": point_share(card),
           "n_cand": sel["log"]["feature"].nunique() if refit_frozen else len(feats),
           "reason_ref": (ref := reason_reference(card, train[final], sc["reason_reference"])),
           "reasons_valid": reason_codes(card, valid[final], ref, min_loss=sc["reason_min_loss"]),
           "reasons_valid_max": reason_codes(card, valid[final], reason_reference(card, train[final], "max"),
                                             min_loss=sc["reason_min_loss"])}

    if not refit_frozen:                       # v2 giữ nguyên kết quả chọn biến của v1
        sel["iv"].to_csv(reports / "scorecard_iv.csv", index=False)
        sel["log"].to_csv(reports / "scorecard_selection_log.csv", index=False)
        sel["curve"].to_csv(reports / "scorecard_curve.csv", index=False)
    points_table(card).to_csv(reports / "scorecard_table.csv", index=False)
    models = Path(cfg["paths"]["models"])
    models.mkdir(exist_ok=True)
    points_table(card).to_csv(models / "scorecard_table.csv", index=False)
    with (models / "scorecard.pkl").open("wb") as fh:
        pickle.dump(card, fh)
    res["reason_ref"].rename("reference_points").to_csv(models / "reason_reference.csv")
    return res


def write_report(cfg: dict, res: dict) -> Path:
    sel, sc = res["sel"], cfg["scorecard"]
    reports = Path(cfg["paths"]["reports"])
    curve, k = sel["curve"], sel["k"]
    peak = curve.loc[curve["gini_check"].idxmax()]
    stages = sel["log"]["stage"].value_counts()
    table = points_table(res["card"])
    coef = pd.Series(res["card"].estimator_.coef_.ravel(), index=res["final"])
    iv = sel["iv"].set_index("name")["iv"]
    fmt_ci = lambda ci: f"{ci[0]:.3f}–{ci[1]:.3f}"
    lines = [
        "# Scorecard champion (Bước 6)", "",
        f"Chạy lúc {datetime.now():%Y-%m-%d %H:%M}. {sample_note(cfg)}. WoE + logistic (optbinning), "
        f"PDO {sc['pdo']}, {sc['base_score']} điểm ≙ odds {sc['base_odds']}:1 (thang điểm, CHƯA phải PD đã hiệu chỉnh).", "",
        "## Spec khoá trước khi đọc valid", "", "```", res["freeze"].strip(), "```", "",
    ] + (["**Bản v2** (decision log #26): dữ liệu point-in-time; **không chọn lại biến** — waterfall và IV dưới đây "
          "là của lần chọn v1 (dữ liệu cũ); hệ số, điểm, Gini là của mô hình học lại trên v2. Bản v1: `reports/v1/`.", ""]
         if res.get("refit_frozen") else []) + [
        "## Waterfall chọn biến (chọn trên tuần 0–44, kiểm trên tuần 45–59 — không dùng valid)", "",
        "| Tầng | Còn lại |", "|---|---:|", f"| Ứng viên sau Bước 5 | {res['n_cand']} |",
    ]
    left = res["n_cand"]
    for st, name in [("độ phủ", f"Độ phủ thật tuần 0–44 ≥ {sc['min_bin_size']:.0%}"), ("iv", f"IV ≥ {sc['iv_min']}"), ("ổn định", "Ổn định 0–44 vs 45–59"), ("tương quan", f"Tương quan WoE < {sc['corr_max']}")]:
        left -= int(stages.get(st, 0))
        lines.append(f"| {name} | {left} |")
    lines += [f"| Forward selection: K nhỏ nhất trong {sc['k_tolerance']} Gini của đỉnh | {k} |",
              f"| Học lại trên tuần 0–59, bỏ biến sai dấu ({len(res['sign_drop'])}) | {k - len(res['sign_drop'])} |",
              f"| Sau kiểm đảo chiều trên valid ({len(res['flipped'])} biến đảo) | {len(res['final'])} |", "",
              f"Đường forward selection: đỉnh Gini kiểm **{peak.gini_check:.3f}** ở K = {int(peak.k)}; "
              f"chọn K = **{k}** (Gini kiểm {curve.loc[curve.k == k, 'gini_check'].iloc[0]:.3f}, "
              f"CI {curve.loc[curve.k == k, 'ci_lo'].iloc[0]:.3f}–{curve.loc[curve.k == k, 'ci_hi'].iloc[0]:.3f}). "
              f"Biến có IV > {sc['iv_review']}: {int((iv > sc['iv_review']).sum())} (IV cao nhất {iv.max():.3f}, `{iv.idxmax()}`).", "",
              "## Biến trong scorecard", "",
              "| # | Biến | IV (0–44) | Hệ số | Biên độ điểm | % biên độ | VIF |", "|---:|---|---:|---:|---:|---:|---:|"]
    rng = table[table["Count"] > 0].groupby("Variable")["Points"].agg(lambda s: s.max() - s.min())
    for i, f in enumerate(res["final"], 1):
        lines.append(f"| {i} | `{f}` | {iv.get(f, np.nan):.3f} | {coef[f]:+.3f} | {rng[f]:.0f} | {res['share'][f]:.0%} | {res['vif'].get(f, np.nan):.2f} |")
    big = res["share"][res["share"] > 0.30]
    lines += ["", f"Biến chiếm > 30% biên độ điểm: {', '.join(f'`{b}`' for b in big.index) if len(big) else 'không có'}. "
              f"VIF lớn nhất {res['vif'].max():.2f} (ngưỡng 5).", ""]
    if res["sign_drop"]:
        lines += ["Bỏ vì sai dấu: " + "; ".join(f"`{f}` ({w})" for f, w in res["sign_drop"].items()), ""]
    lines += ["## Kiểm đảo chiều WoE: train (0–59) vs valid — quy tắc viết trong spec trước khi đọc", "",
              f"- Biến đảo chiều: {', '.join(f'`{f}`' for f in res['flipped']) if res['flipped'] else '**không có**'}"
              f" · dùng valid để chọn: **{'có' if res['used_valid_to_choose'] else 'không'}**",
              f"- Biến có < 2 bin đủ {sc['stability_min_bad']} ca vỡ nợ ở valid (không so được thứ tự): "
              f"{int(res['flips']['n_bins_compared'].lt(2).sum())}", "",
              "## Kết quả (Gini trên xác suất chưa làm tròn điểm)", "",
              "| Tập | Gini (CI 95%) | O/E |", "|---|---:|---:|",
              f"| Train tuần 0–59 | {res['gini_train']:.3f} ({fmt_ci(res['ci_train'])}) | {res['oe_train']:.2f} |",
              f"| Valid tuần 60–74 | **{res['gini_valid']:.3f}** ({fmt_ci(res['ci_valid'])}) | {res['oe_valid']:.2f} |", "",
              f"Khoảng cách train–valid {res['gini_train'] - res['gini_valid']:.3f}. Gini valid tính trên điểm đã làm tròn: "
              f"{res['gini_rounded_valid']:.3f}. Tham chiếu (KHÔNG phải so sánh chính thức — paired CI ở Bước 7): "
              "LightGBM mặc định trên cùng bộ biến sau audit — xem `leakage_report.md` mục B4.", "",
              "### Gini theo tháng", "", "| Tập | Tháng | Hồ sơ | Vỡ nợ | Gini | O/E | Tin cậy |", "|---|---|---:|---:|---:|---:|:---:|"]
    lines += [f"| {r.split} | {r.month} | {r.n:,} | {r.n_bad} | {r.gini:.3f} | {r.oe:.2f} | {'✅' if r.reliable else '⚠️'} |"
              for r in res["monthly"].itertuples()]
    lines += ["", "## Lý do từ chối trên valid — mốc so sánh nào?", "",
              f"Mốc đang dùng: **{sc['reason_reference']}** (điểm trung bình quần thể train). Bỏ biến mất < {sc['reason_min_loss']} điểm.", "",
              "| Mốc | Lý do số 1 phổ biến nhất (tỷ lệ hồ sơ) | Không có lý do |", "|---|---|---:|"]
    for name, rc in (("mean (đang dùng)", res["reasons_valid"]), ("max (so với bin tốt nhất)", res["reasons_valid_max"])):
        top = rc["reason_1"].value_counts(normalize=True).head(3)
        lines.append(f"| {name} | " + "; ".join(f"`{v}` {s:.0%}" for v, s in top.items()) + f" | {rc['reason_1'].isna().mean():.1%} |")
    lines.append("")
    path = reports / "scorecard_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    cfg = load_config()
    res = run(cfg, refit_frozen=len(sys.argv) > 1 and sys.argv[1] == "refit")
    print(write_report(cfg, res).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
