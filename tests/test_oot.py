"""Kiểm tra Bước 9 (src/crs/oot.py) — không cần dữ liệu OOT thật."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from crs import oot
from crs.config import ROOT


def test_verdict_boundaries():
    assert oot.verdict_gini(0.90, 0.90, 0.80) == "đạt"            # đúng bằng ngưỡng đạt → đạt
    assert oot.verdict_gini(0.80, 0.90, 0.80) == "vàng"           # đúng bằng ngưỡng trượt → vàng
    assert oot.verdict_gini(0.7999, 0.90, 0.80) == "trượt"
    bands = {"pass": [0.8, 1.2], "amber": [0.7, 1.3]}
    assert [oot.verdict_slope(b, bands) for b in (0.8, 0.79, 0.7, 0.69, 1.31)] == ["đạt", "vàng", "vàng", "trượt", "trượt"]
    monthly = pd.DataFrame({"month": ["2020-06", "2020-07"], "n_bad": [10, 40], "gini": [0.1, 0.6]})
    assert oot.monthly_downgrade("đạt", monthly, 0.5) == ("đạt", [])          # tháng < 30 ca không tính
    monthly.loc[1, "gini"] = 0.4
    assert oot.monthly_downgrade("đạt", monthly, 0.5) == ("vàng", ["2020-07"])
    assert oot.monthly_downgrade("trượt", monthly, 0.5)[0] == "trượt"           # không bao giờ nhẹ đi
    assert oot.worst("đạt", "vàng", "đạt") == "vàng"


def test_switch_only_if_all_four_conditions():
    full = {"C1": True, "C2": True, "C3": True, "C4": True}
    assert oot.recommend_switch(full)
    for k in full:
        assert not oot.recommend_switch({**full, k: False})


def test_oot_ref_thresholds_follow_acceptance_yaml():
    acc = yaml.safe_load((ROOT / "configs" / "oot_acceptance.yaml").read_text(encoding="utf-8"))
    mult = lambda s: float(re.search(r"([\d.]+)\*ref", s).group(1))
    ref = json.loads((ROOT / "reports" / "full" / "oot_ref.json").read_text(encoding="utf-8"))
    for m in ref["models"].values():
        assert m["pass_if_gini_ge"] == pytest.approx(mult(acc["discrimination"]["pass"]) * m["ref_gini_valid_full"])
        assert m["fail_if_gini_lt"] == pytest.approx(mult(acc["discrimination"]["fail"]) * m["ref_gini_valid_full"])
        assert m["monthly_amber_if_lt"] == pytest.approx(mult(acc["discrimination"]["monthly"]["amber_if"]) * m["ref_gini_valid_full"])


def test_only_oot_module_reads_oot():
    """Chỉ src/crs/oot.py (Bước 9) và src/crs/monitoring/oot_x.py (Bước 10, chỉ X, decision log #33) được GỌI
    load(..., allow_oot=True) (bỏ qua chữ trong docstring/chú thích)."""
    import ast
    hits = set()
    for p in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and any(k.arg == "allow_oot" and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                                                  for k in node.keywords):
                hits.add(p.relative_to(ROOT).as_posix())
    assert hits == {"src/crs/oot.py", "src/crs/monitoring/oot_x.py"}


def test_score_and_join_refuse_after_labels_joined(tmp_path, monkeypatch):
    P = {"rep": tmp_path, "mod": tmp_path, "freeze": tmp_path / "oot_freeze.txt", "step8b": tmp_path / "s8b.txt",
         "ref": tmp_path / "ref.json", "preds_x": tmp_path / "x.parquet", "preds": tmp_path / "y.parquet",
         "preds_0_74": tmp_path / "p.parquet"}
    monkeypatch.setattr(oot, "paths", lambda cfg: P)
    P["freeze"].write_text("=== KHOÁ\nS2 ghép nhãn lúc …\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        oot.score({})
    with pytest.raises(SystemExit):
        oot.join_labels({})
    P["freeze"].write_text("=== KHOÁ\n", encoding="utf-8")
    P["preds"].write_bytes(b"x")                                    # file nhãn đã có → cũng từ chối
    with pytest.raises(SystemExit):
        oot.score({})


def test_score_frame_has_no_target_and_is_deterministic():
    class Card:
        class binning_process_:
            variable_names = ["a"]
        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-X["a"].to_numpy()))
            return np.c_[1 - p, p]
        def score(self, X):
            return 600 - 20 * X["a"].to_numpy()

    class Booster:
        def predict(self, X):
            return 1 / (1 + np.exp(-2 * X["a"].to_numpy()))

    d = pd.DataFrame({"case_id": [1, 2, 3], "WEEK_NUM": [75, 76, 77], "a": np.array([-3.0, 0.0, 2.0], np.float32),
                      "date_decision": pd.to_datetime(["2020-06-10"] * 3)})
    meta = {"lgbm": {"features": ["a"], "categorical": []}}
    cal = {"master_scale_edges": [0.1, 0.5], "cutoff": {"scorecard_score": 580, "lgbm_pd": 0.5},
           "calibration": {m: {"a": 0.0, "b": 1.0} for m in ("scorecard", "lgbm")}}
    a, b = (oot.score_frame(d, Card(), Booster(), meta, cal, 1e-6) for _ in range(2))
    assert "target" not in a.columns
    pd.testing.assert_frame_equal(a, b)
    assert a["approve_champ"].tolist() == [True, True, False] and a["grade_scorecard"].tolist() == [1, 3, 3]
