"""Bước 11 — API chấm điểm (demo trên feature đã tổng hợp). Chạy: `make serve` rồi mở http://127.0.0.1:8000/docs

  POST /score        — 1 hồ sơ  → khuyến nghị approve/decline của scorecard (champion) + lý do + cờ dữ liệu
  POST /score/batch  — tối đa 1.000 hồ sơ
  GET  /model-info   — sha256 mô hình, phiên bản thư viện, cut-off, vùng thẩm định, luật quyết định
Chỉ là KHUYẾN NGHỊ (người quyết định). LightGBM chạy bóng: chỉ ghi vào log, không có trong phản hồi.
Không dùng `from __future__ import annotations`: FastAPI cần đọc được kiểu của model dựng trong create_app.
"""

import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from crs.config import load_config
from crs.serving.bundle import Bundle, load_bundle, score_records
from crs.serving.schema import make_models


def _audit(b: Bundle, resp: list[dict], shadow: list[dict], ms: float) -> None:
    """1 dòng JSON / hồ sơ: không có giá trị feature thô (giảm dữ liệu cá nhân)."""
    if b.audit_path is None:
        return
    b.audit_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with b.audit_path.open("a", encoding="utf-8") as fh:
        for r, s in zip(resp, shadow):
            keep = {k: r[k] for k in ("request_id", "application_id", "score", "recommendation", "manual_review",
                                      "reasons_internal", "data_quality")}
            fh.write(json.dumps({"ts": now, **keep, "shadow_lgbm": s, "latency_ms": round(ms, 1),
                                 "model": r["model_sha256"]}, ensure_ascii=False) + "\n")


def create_app(bundle: Bundle | None = None) -> FastAPI:
    """Nạp mô hình 1 lần khi tạo app (schema dựng từ danh sách biến của mô hình). Test truyền bundle giả."""
    b = bundle or load_bundle(load_config())
    app = FastAPI(title="credit-risk-stability — chấm điểm (demo)")
    ScoreRequest, BatchRequest = make_models(b.sc_feats, b.all_feats, set(b.cat_map) & set(b.all_feats))
    short = {k.split("/")[-1]: v[:12] for k, v in b.versions.get("sha256", {}).items()}

    def run(items: list) -> list[dict]:
        t0 = time.perf_counter()
        recs = [{"application_id": it.application_id, **it.features.model_dump(),
                 "_all_features": len(it.features.model_fields_set) == len(b.all_feats)} for it in items]
        resp, shadow = score_records(recs, b)
        for r in resp:
            r["request_id"] = str(uuid.uuid4())
            r["model_sha256"] = short
        _audit(b, resp, shadow, (time.perf_counter() - t0) * 1000)
        return resp

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")                    # mở http://127.0.0.1:8000 → thẳng trang thử API

    @app.post("/score")
    def score(req: ScoreRequest) -> dict:
        return run([req])[0]

    @app.post("/score/batch")
    def score_batch(req: BatchRequest) -> dict:
        return {"results": run(req.items)}

    @app.get("/model-info")
    def model_info() -> dict:
        cut = b.cal["cutoff"]
        return {"champion": "scorecard (19 biến)", "challenger": "LightGBM — chạy bóng, KHÔNG dùng để quyết định",
                "rule": f"approve nếu điểm scorecard ≥ {cut['scorecard_score']}", "cutoff": cut["scorecard_score"],
                "manual_review_pd": cut["review_zone_pd"], "required_features": b.sc_feats,
                "n_optional_features": len(b.all_feats) - len(b.sc_feats), **b.versions,
                "note": "Demo trên feature đã tổng hợp (Kaggle Home Credit); chỉ là khuyến nghị, người quyết định."}

    return app


def __getattr__(name: str):
    """`uvicorn crs.serving.app:app` — chỉ nạp mô hình khi thật sự chạy server (test không cần mô hình)."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
