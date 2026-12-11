"""Bước 11 — kiểm chấp nhận: API có cho ĐÚNG kết quả của mô hình đã kiểm định không? (decision log #35)

20.000 hồ sơ VALID (chọn cố định theo seed) đọc THÔ từ features.parquet (float64, chuỗi) → json.dumps → HTTP /score/batch
→ so với preds_0_74.parquet (Bước 8b): điểm, khuyến nghị, hạng TRÙNG TUYỆT ĐỐI; PD lệch ≤ 1e-9.
LightGBM không có trong phản hồi (chạy bóng) → so trong tiến trình bằng cùng hàm prepare.

  CRS_CONFIG=configs/config_full.yaml python -m crs.serving.parity     (hoặc `make api-parity`)
"""
import json
import time
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from crs.audit.rules import sha256
from crs.models.calibrate import apply_calibration, assign_grade
from crs.oot import _cfg, _git, _rel, paths, score_frame
from crs.serving.app import create_app
from crs.serving.bundle import load_bundle, prepare

N, SEED, BATCH, TOL = 20_000, 42, 1000, 1e-9


def to_json(df: pd.DataFrame, b) -> list[dict]:
    """Giống một hệ thống phía trước gửi sang: số → float, chữ → str, thiếu → null."""
    rows = []
    for r in df.to_dict("records"):
        feats = {f: None if pd.isna(r[f]) else (str(r[f]) if f in b.cat_map else float(r[f])) for f in b.all_feats}
        rows.append({"application_id": str(int(r["case_id"])), "features": feats})
    return json.loads(json.dumps(rows))                     # đi qua JSON thật


def main() -> None:
    cfg = _cfg()
    P = paths(cfg)
    b = load_bundle(cfg)
    b.audit_path = None                                     # kiểm thử: không ghi log nghiệp vụ
    client = TestClient(create_app(b))
    cols = ", ".join(f'"{f}"' for f in b.all_feats)
    raw = duckdb.connect().execute(
        f"SELECT case_id, {cols} FROM read_parquet('{cfg['paths']['features']}') WHERE WEEK_NUM BETWEEN 60 AND 74").df()
    raw = raw.sample(N, random_state=SEED).sort_values("case_id").reset_index(drop=True)
    items = to_json(raw, b)

    t0 = time.perf_counter()
    res = []
    for i in range(0, N, BATCH):
        r = client.post("/score/batch", json={"items": items[i:i + BATCH]})
        r.raise_for_status()
        res += r.json()["results"]
    secs = time.perf_counter() - t0
    lat = []
    for it in items[:500]:                                   # độ trễ 1 hồ sơ / 1 yêu cầu (có đủ 300 biến → có chạy bóng)
        t1 = time.perf_counter()
        client.post("/score", json=it).raise_for_status()
        lat.append((time.perf_counter() - t1) * 1000)
    api = pd.DataFrame(res).assign(case_id=lambda x: x["application_id"].astype(int))

    old = pd.read_parquet(P["preds_0_74"]).set_index("case_id").loc[api["case_id"]].reset_index()
    cal, cut = b.cal, b.cal["cutoff"]["scorecard_score"]
    c = cal["calibration"]["scorecard"]
    pd_old = apply_calibration(old["p_scorecard"], c["a"], c["b"], b.clip)
    df, _ = prepare([{**it["features"], "application_id": it["application_id"]} for it in items], b)
    lg = score_frame(df, b.card, b.booster, b.meta, cal, b.clip)

    checks = {
        "điểm scorecard khác (số hồ sơ)": int((api["score"].to_numpy() != old["score_scorecard"].to_numpy()).sum()),
        "khuyến nghị khác": int(((api["recommendation"] == "approve").to_numpy() != (old["score_scorecard"] >= cut).to_numpy()).sum()),
        "hạng khác": int((api["grade"].to_numpy() != assign_grade(pd_old, cal["master_scale_edges"])).sum()),
        "PD scorecard lệch lớn nhất": float(np.abs(api["pd"].to_numpy() - pd_old).max()),
        "PD thô LightGBM lệch lớn nhất (trong tiến trình)": float(np.abs(lg["p_lgbm"].to_numpy() - old["p_lgbm"].to_numpy()).max()),
    }
    ok = all(v == 0 for k, v in checks.items() if "khác" in k) and all(v <= TOL for k, v in checks.items() if "lệch" in k)
    lines = [f"# Bước 11 — API khớp mô hình đã kiểm định? {'ĐẠT' if ok else 'KHÔNG ĐẠT'}", "",
             f"{N:,} hồ sơ valid (tuần 60–74, seed {SEED}) đọc thô từ `features.parquet` → JSON → HTTP `/score/batch` "
             f"(lô {BATCH}) → so với `preds_0_74.parquet` (Bước 8b). Ngưỡng: khác = 0, lệch ≤ {TOL:g}.", "",
             "| Kiểm tra | Kết quả |", "|---|---:|"] + [f"| {k} | {v:g} |" for k, v in checks.items()] + [
             "", f"Tốc độ (TestClient, 1 tiến trình): {N / secs:,.0f} hồ sơ/giây theo lô {BATCH} ({secs:.1f} giây).",
             f"Độ trễ 1 yêu cầu (500 lần, TestClient, không qua mạng): p50 {np.percentile(lat, 50):.0f} ms · "
             f"p95 {np.percentile(lat, 95):.0f} ms · p99 {np.percentile(lat, 99):.0f} ms.",
             f"Khuyến nghị: duyệt {(api['recommendation'] == 'approve').mean():.1%}, vùng thẩm định "
             f"{api['manual_review'].mean():.1%}; danh mục lạ → OTHER: {sum(bool(d['unknown_category']) for d in api['data_quality'])} hồ sơ.",
             "", f"Lúc {datetime.now():%Y-%m-%d %H:%M:%S}; git {_git('rev-parse', '--short', 'HEAD')}; mô hình: "
             + ", ".join(f"`{k.split('/')[-1]}` {v[:12]}" for k, v in b.versions["sha256"].items())]
    out = P["rep"] / "api_parity.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"sha256 {_rel(out)}: {sha256(out)}")
    if not ok:
        raise SystemExit("API KHÁC mô hình đã kiểm định — sửa trước khi dùng")


if __name__ == "__main__":
    main()
