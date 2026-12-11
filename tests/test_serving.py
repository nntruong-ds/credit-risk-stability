"""Kiểm tra Bước 11 (src/crs/serving). Mô hình THẬT KHÔNG có trong git → test 1–7 dựng một scorecard + LightGBM nhỏ
trên dữ liệu giả (cùng loại đối tượng optbinning / LightGBM); test 8 chỉ chạy trên máy có models/full."""
import dataclasses
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from optbinning import BinningProcess, Scorecard
from sklearn.linear_model import LogisticRegression

from crs.audit.leakage import apply_placeholder
from crs.config import ROOT
from crs.features.categorical import OTHER
from crs.serving.app import create_app
from crs.serving.bundle import GENERIC_REASON, Bundle

CAT_MAP = {"edu_ph": ["a55475b1", "HIGH", "LOW"], "edu_real": ["a55475b1", "X", "Y"], "inc": ["W", "S"]}
SC = ["num_a", "num_b", "edu_ph", "edu_real", "inc"]
LG = SC + ["extra_num"]


def _frame(n: int, rng) -> pd.DataFrame:
    d = {"num_a": rng.normal(0, 1, n).astype(np.float32), "num_b": rng.normal(0, 1, n).astype(np.float32),
         "extra_num": rng.normal(0, 1, n).astype(np.float32)}
    for c, v in CAT_MAP.items():
        d[c] = pd.Categorical(rng.choice(v, n), categories=v + [OTHER])
    return apply_placeholder(pd.DataFrame(d), ["edu_ph"])


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Bundle:
    rng = np.random.default_rng(0)
    X = _frame(4000, rng)
    y = (rng.random(4000) < 1 / (1 + np.exp(2.5 - 1.2 * X["num_a"] - 0.8 * (X["inc"] == "S")))).astype(int)
    card = Scorecard(binning_process=BinningProcess(SC, categorical_variables=["edu_ph", "edu_real", "inc"]),
                     estimator=LogisticRegression(), scaling_method="pdo_odds",
                     scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600}).fit(X[SC], y)
    booster = lgb.train({"objective": "binary", "num_leaves": 4, "verbose": -1}, lgb.Dataset(X[LG], y), 20)
    cal = {"calibration": {m: {"a": 0.0, "b": 1.0} for m in ("scorecard", "lgbm")},
           "master_scale_edges": [0.05, 0.1, 0.2], "cutoff": {"scorecard_score": 600.0, "lgbm_pd": 0.2,
                                                             "review_zone_pd": [0.1, 0.2]}}
    groups = {"num_a": "tre_han", "num_b": "quan_he", "edu_ph": "nhan_khau", "edu_real": "nhan_khau", "inc": "nhan_khau"}
    labels = {"tre_han": ("Trễ hạn", True), "quan_he": ("Quan hệ vay", True), "nhan_khau": ("Nhân khẩu", False),
              "khac": ("Khác", False)}
    return Bundle(card, booster, {"lgbm": {"features": LG, "categorical": list(CAT_MAP)}}, cal, 1e-6, ["edu_ph"],
                  CAT_MAP, card.transform(X[SC]).mean(), groups, labels, 5.0, {},
                  tmp_path_factory.mktemp("api") / "audit.jsonl")


def _req(**over):
    f = {"num_a": 0.3, "num_b": -0.2, "edu_ph": "HIGH", "edu_real": "X", "inc": "W", "extra_num": 0.1}
    f.update(over)
    return {"application_id": "A1", "features": f}


def _post(b, body, path="/score"):
    return TestClient(create_app(b)).post(path, json=body)


def test_schema_rejects_missing_required_and_unknown_keys(bundle):
    body = _req()
    del body["features"]["num_b"]
    assert _post(bundle, body).status_code == 422                    # quên gửi biến scorecard
    assert _post(bundle, _req(pers1_first_sex_738L="F")).status_code == 422   # khoá lạ (vd giới tính)
    assert _post(bundle, _req(num_a=None)).status_code == 200           # null = 'biết là thiếu' → được


def test_rare_category_becomes_other_like_feature_build(bundle):
    a, b = _post(bundle, _req(inc="ZZZ_NEW")).json(), _post(bundle, _req(inc=OTHER)).json()
    assert a["data_quality"]["unknown_category"] == ["inc"] and b["data_quality"]["unknown_category"] == []
    assert a["score"] == b["score"]


def test_placeholder_only_in_listed_columns(bundle):
    r = _post(bundle, _req(edu_ph="a55475b1", edu_real="a55475b1")).json()["data_quality"]
    assert r["placeholder"] == ["edu_ph"] and r["missing"] == ["edu_ph"]    # edu_real: 'a55475b1' là danh mục thật


def test_key_order_irrelevant_and_all_null_ok(bundle):
    body = _req()
    shuffled = {"application_id": "A1", "features": dict(reversed(list(body["features"].items())))}
    a, b = _post(bundle, body).json(), _post(bundle, shuffled).json()
    a.pop("request_id"), b.pop("request_id")
    assert a == b
    r = _post(bundle, {"application_id": "A2", "features": {f: None for f in SC}})
    assert r.status_code == 200 and r.json()["data_quality"]["n_missing"] == len(SC)


def test_recommendation_flips_exactly_at_cutoff_and_review_flag_is_info_only(bundle):
    s = _post(bundle, _req()).json()["score"]
    at = dataclasses.replace(bundle, cal={**bundle.cal, "cutoff": {**bundle.cal["cutoff"], "scorecard_score": s}})
    above = dataclasses.replace(bundle, cal={**bundle.cal, "cutoff": {**bundle.cal["cutoff"], "scorecard_score": s + 1e-9}})
    assert _post(at, _req()).json()["recommendation"] == "approve"     # điểm = cut-off → duyệt
    assert _post(above, _req()).json()["recommendation"] == "decline"
    wide = dataclasses.replace(at, cal={**at.cal, "cutoff": {**at.cal["cutoff"], "review_zone_pd": [0.0, 1.0]}})
    r = _post(wide, _req()).json()
    assert r["manual_review"] and r["recommendation"] == "approve"     # vùng thẩm định không đổi khuyến nghị


def test_customer_reasons(bundle):
    ok = dataclasses.replace(bundle, cal={**bundle.cal, "cutoff": {**bundle.cal["cutoff"], "scorecard_score": -1e9}})
    no = dataclasses.replace(bundle, cal={**bundle.cal, "cutoff": {**bundle.cal["cutoff"], "scorecard_score": 1e9}})
    bad = _req(num_a=3.0, num_b=2.0, inc="S")
    assert _post(ok, bad).json()["reasons_customer"] == []             # được duyệt → không gửi lý do
    r = _post(no, bad).json()
    facing = {lab for lab, f in bundle.labels.values() if f}
    assert r["reasons_customer"] and set(r["reasons_customer"]) <= facing          # chỉ nhóm được gửi cho khách
    assert len(set(r["reasons_customer"])) == len(r["reasons_customer"])         # không trùng
    hidden = dataclasses.replace(no, labels={k: (lab, False) for k, (lab, _) in bundle.labels.items()})
    r = _post(hidden, bad).json()
    assert r["reasons_customer"] == [GENERIC_REASON] and r["primary_driver_internal_only"]


def test_batch_and_audit_log_without_raw_values(bundle):
    bundle.audit_path.unlink(missing_ok=True)
    r = _post(bundle, {"items": [_req(), _req(num_a=None)]}, "/score/batch")
    assert r.status_code == 200 and len(r.json()["results"]) == 2
    logs = [json.loads(x) for x in bundle.audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(logs) == 2 and set(logs[0]) == {"ts", "request_id", "application_id", "score", "recommendation",
                                               "manual_review", "reasons_internal", "data_quality", "shadow_lgbm",
                                               "latency_ms", "model"}             # không có giá trị feature thô
    assert logs[0]["shadow_lgbm"].keys() >= {"pd_lgbm", "agrees"}     # đủ 6 biến → có chạy bóng
    assert "pd_lgbm" not in r.json()["results"][0]                     # bóng KHÔNG nằm trong phản hồi


REAL = ROOT / "models" / "full" / "scorecard.pkl"


@pytest.mark.skipif(not REAL.exists(), reason="cần models/full (chỉ có trên máy dev; không có trong git)")
def test_api_matches_validated_batch_scores(monkeypatch):
    monkeypatch.setenv("CRS_CONFIG", "configs/config_full.yaml")
    from crs.serving import parity
    from crs.serving.bundle import load_bundle
    cfg = parity._cfg()
    b = load_bundle(cfg)
    b.audit_path = None
    import duckdb
    cols = ", ".join(f'"{f}"' for f in b.all_feats)
    raw = duckdb.connect().execute(f"SELECT case_id, {cols} FROM read_parquet('{cfg['paths']['features']}') "
                                   "WHERE WEEK_NUM BETWEEN 60 AND 74 ORDER BY hash(case_id) LIMIT 500").df()
    res = _post(b, {"items": parity.to_json(raw, b)}, "/score/batch").json()["results"]
    old = pd.read_parquet(Path(cfg["paths"]["preds"])).set_index("case_id")
    got = pd.Series({int(r["application_id"]): r["score"] for r in res})
    assert (got.to_numpy() == old.loc[got.index, "score_scorecard"].to_numpy()).all()


@pytest.mark.parametrize("tamper", ["scorecard.pkl", "reason_groups.yaml", "reason_reference.csv"])
def test_refuses_to_start_if_any_frozen_file_changed(tmp_path, monkeypatch, tamper):
    """Mô hình (khoá Bước 9), cấu hình lý do (khoá 8b), mốc lý do (khoá Bước 11): sửa 1 file → API không khởi động."""
    from crs.serving import bundle as B
    monkeypatch.setattr(B, "_rel", lambda f: Path(f).name)              # file tạm nằm ngoài repo
    groups = {tmp_path / "oot_freeze.txt": [tmp_path / "scorecard.pkl", tmp_path / "calibration.json"],
              tmp_path / "step8b_freeze.txt": [tmp_path / "reason_groups.yaml"],
              tmp_path / "api_freeze.txt": [tmp_path / "reason_reference.csv"]}
    monkeypatch.setattr(B, "frozen_groups", lambda cfg: groups)
    monkeypatch.setattr(B, "paths", lambda cfg: {})
    for log, files in groups.items():
        for f in files:
            f.write_text("x", encoding="utf-8")
        log.write_text("=== KHOÁ\n" + "".join(f"sha256 {f.name}: {B.sha256(f)}\n" for f in files), encoding="utf-8")
    (tmp_path / tamper).write_text("đã sửa sau khi khoá", encoding="utf-8")
    with pytest.raises(SystemExit, match=tamper.replace(".", r"\.")):
        B.load_bundle({})


def test_root_redirects_to_docs(bundle):
    r = TestClient(create_app(bundle)).get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"
