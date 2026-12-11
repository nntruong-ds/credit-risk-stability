"""Bước 11 — chấm MỘT hồ sơ (hoặc một lô) bằng ĐÚNG mô hình đã kiểm định ở Bước 9. Decision log #35.

Đầu vào là feature ĐÃ TỔNG HỢP (như một dòng của features.parquet) — dự án không có pipeline dữ liệu thô → feature.
Dựng bảng giống hệt split.load + apply_placeholder rồi gọi lại oot.score_frame (không viết lại cách chấm):
  số → float32 · danh mục: giá trị không có trong bảng mã → OTHER (như features/build.py map_rare), null giữ null
  → pd.Categorical theo đúng thứ tự bảng mã · mã giữ chỗ 'a55475b1' → NaN CHỈ ở các cột đã liệt kê.
"""
from __future__ import annotations

import json
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from crs.audit.leakage import apply_placeholder
from crs.audit.rules import sha256
from crs.config import ROOT
from crs.features.categorical import OTHER
from crs.models.benchmark import group_of
from crs.models.scorecard import reason_codes, reason_reference
from crs.oot import _last_block, _models, _rel, paths, score_frame
from crs.split import load, view

PLACEHOLDER = "a55475b1"
MISSING_PREFIX = "Không có thông tin về "
GENERIC_REASON = "Hồ sơ chưa đáp ứng tiêu chí thẩm định tín dụng tổng thể của ngân hàng"
API_FREEZE = "api_freeze.txt"


@dataclass
class Bundle:
    card: object
    booster: object
    meta: dict
    cal: dict
    clip: float
    placeholder: list[str]
    cat_map: dict[str, list[str]]
    reference: pd.Series
    groups: dict[str, str]                      # biến → nhóm lý do
    labels: dict[str, tuple[str, bool]]         # nhóm → (nhãn, customer_facing)
    min_loss: float
    versions: dict = field(default_factory=dict)
    audit_path: Path | None = None

    @property
    def sc_feats(self) -> list[str]:
        return list(self.card.binning_process_.variable_names)

    @property
    def all_feats(self) -> list[str]:
        return list(dict.fromkeys(list(self.meta["lgbm"]["features"]) + self.sc_feats))


def group_labels(cfg: dict) -> dict[str, tuple[str, bool]]:
    out = {}
    for g in cfg["groups"]:
        out.setdefault(g["key"], (g["label"], bool(g["customer_facing"])))
    out.setdefault("khac", (cfg.get("other_label", "Khác"), False))
    return out


def frozen_groups(cfg: dict) -> dict[Path, list[Path]]:
    """File khoá → các file API dùng phải trùng sha256 trong lần khoá gần nhất của file đó."""
    P = paths(cfg)
    return {P["freeze"]: [P["mod"] / f for f in ("scorecard.pkl", "lgbm_0_59.txt", "benchmark_meta.json", "calibration.json")]
                         + [Path(cfg["paths"]["categorical_map"]), P["rep"] / "feature_audit.csv"],          # Bước 9
            P["step8b"]: [ROOT / "configs" / "calibration_spec.yaml", ROOT / "configs" / "reason_groups.yaml"],  # 8b
            P["rep"] / API_FREEZE: [P["mod"] / "reason_reference.csv"]}                                         # Bước 11


def load_bundle(cfg: dict) -> Bundle:
    """Nạp 1 lần. Từ chối khởi động nếu BẤT KỲ file nào API dùng khác sha256 đã khoá (Bước 8b, 9, 11)."""
    P = paths(cfg)
    bad = []
    for log, files in frozen_groups(cfg).items():
        frozen = _last_block(log.read_text(encoding="utf-8")) if log.exists() else {}
        bad += [_rel(f) for f in files if frozen.get(_rel(f)) != sha256(f)]
    if bad:
        raise SystemExit(f"File khác bản đã khoá: {bad} → không khởi động API (thiếu khoá lý do: `make api-freeze`)")
    files = [f for fs in frozen_groups(cfg).values() for f in fs]
    card, booster, meta, cal, clip, placeholder = _models(cfg)
    gcfg = yaml.safe_load((ROOT / "configs" / "reason_groups.yaml").read_text(encoding="utf-8"))
    sc = list(card.binning_process_.variable_names)
    git = next((ln.split()[2] for ln in P["freeze"].read_text(encoding="utf-8").splitlines() if ln.startswith("git HEAD")), "?")
    import lightgbm
    import optbinning
    versions = {"sha256": {_rel(f): sha256(f) for f in files}, "git_at_oot_freeze": git,
                "optbinning": optbinning.__version__, "lightgbm": lightgbm.__version__}
    return Bundle(card, booster, meta, cal, clip, placeholder,
                  json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8")),
                  pd.read_csv(P["mod"] / "reason_reference.csv", index_col=0)["reference_points"],
                  group_of(sc, gcfg), group_labels(gcfg), cfg["scorecard"]["reason_min_loss"], versions,
                  Path(cfg["paths"]["preds"]).parent / "api_audit.jsonl")


def freeze_reference(cfg: dict) -> None:
    """Khoá mốc lý do từ chối: TÍNH LẠI từ train (tuần 0–59) bằng scorecard đã khoá, phải trùng file rồi mới ghi sha256.
    Mốc này sinh ở Bước 6 nhưng chưa nằm trong file khoá nào (rà soát PHẦN S) — nên chứng minh, không chỉ ghi hash."""
    P = paths(cfg)
    card, _, _, _, _, placeholder = _models(cfg)
    feats = list(card.binning_process_.variable_names)
    X = apply_placeholder(load(cfg, "train", columns=feats, with_target=False), placeholder)
    ref = reason_reference(card, view(X, feats), "mean")
    path = P["mod"] / "reason_reference.csv"
    saved = pd.read_csv(path, index_col=0)["reference_points"]
    diff = float((ref - saved.reindex(ref.index)).abs().max())
    if not diff <= 1e-9:
        raise SystemExit(f"reason_reference.csv KHÁC mốc tính lại từ train (lệch {diff}) → không khoá")
    lines = [f"=== KHOÁ lúc {datetime.now():%Y-%m-%d %H:%M:%S} — mốc lý do từ chối (tính lại từ train 0–59, "
             f"{len(X):,} hồ sơ: lệch lớn nhất {diff:g})", f"sha256 {_rel(path)}: {sha256(path)}"]
    with (P["rep"] / API_FREEZE).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def prepare(records: list[dict], b: Bundle) -> tuple[pd.DataFrame, list[dict]]:
    """JSON → bảng có kiểu y như split.load + apply_placeholder. Trả kèm cờ chất lượng dữ liệu cho từng hồ sơ."""
    n = len(records)
    dq = [{"missing": [], "unknown_category": [], "placeholder": []} for _ in range(n)]
    data = {"case_id": np.arange(n), "WEEK_NUM": np.full(n, -1), "date_decision": pd.NaT}
    for c in b.all_feats:
        vals = [r.get(c) for r in records]
        if c in b.cat_map:
            cats = list(dict.fromkeys(b.cat_map[c] + [OTHER]))
            known = set(cats)
            for i, v in enumerate(vals):
                if v is not None and v not in known:
                    vals[i] = OTHER                                     # như map_rare khi dựng feature
                    dq[i]["unknown_category"].append(c)
                if v == PLACEHOLDER and c in b.placeholder:
                    dq[i]["placeholder"].append(c)
            data[c] = pd.Categorical(vals, categories=cats)
        else:
            data[c] = np.array([np.nan if v is None else v for v in vals], dtype=np.float64).astype(np.float32)
    df = apply_placeholder(pd.DataFrame(data), b.placeholder)
    for i in range(n):
        dq[i]["missing"] = [c for c in b.sc_feats if pd.isna(df[c].iloc[i])]
        dq[i]["n_missing"] = len(dq[i]["missing"])
    return df, dq


def _reasons(b: Bundle, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mọi biến mất ≥ min_loss điểm, xếp theo điểm mất (scorecard.reason_codes) + số điểm mất."""
    rc = reason_codes(b.card, X, b.reference, k=len(b.sc_feats), min_loss=b.min_loss)
    pts = b.card.transform(X)
    return rc, b.reference[pts.columns] - pts


def score_records(records: list[dict], b: Bundle) -> tuple[list[dict], list[dict]]:
    """→ (phản hồi cho từng hồ sơ, bản ghi bóng LightGBM cho log). Khuyến nghị = luật đã khoá của scorecard."""
    df, dq = prepare(records, b)
    out = score_frame(df, b.card, b.booster, b.meta, b.cal, b.clip)
    rc, loss = _reasons(b, df[b.sc_feats])
    lo, hi = b.cal["cutoff"]["review_zone_pd"]
    resp, shadow = [], []
    for i, r in enumerate(records):
        approve = bool(out["approve_champ"].iat[i])
        internal, customer = [], []
        for name in rc.iloc[i].dropna():
            var = name.removeprefix(MISSING_PREFIX)
            g = b.groups.get(var, "khac")
            label, facing = b.labels[g]
            item = {"feature": var, "group": g, "points_lost": round(float(loss[var].iat[i]), 2),
                    "missing": name.startswith(MISSING_PREFIX)}
            if len(internal) < 3:
                internal.append(item)
            if facing and label not in customer and len(customer) < 3:
                customer.append(label)
        pd_sc = float(out["pd_scorecard"].iat[i])
        resp.append({
            "application_id": r["application_id"],
            "score": float(out["score_scorecard"].iat[i]), "pd": pd_sc, "grade": int(out["grade_scorecard"].iat[i]),
            "recommendation": "approve" if approve else "decline",
            "manual_review": bool(lo <= pd_sc < hi),
            "reasons_internal": internal,
            "reasons_customer": [] if approve else (customer or [GENERIC_REASON]),
            "primary_driver_internal_only": (not approve) and not customer,
            "data_quality": dq[i]})
        if r.get("_all_features"):
            shadow.append({"pd_lgbm": float(out["pd_lgbm"].iat[i]), "grade_lgbm": int(out["grade_lgbm"].iat[i]),
                           "would_approve": bool(out["approve_chal"].iat[i]),
                           "agrees": bool(out["approve_chal"].iat[i]) == approve})
        else:
            shadow.append({"status": "bỏ qua: thiếu biến LightGBM"})
    return resp, shadow
