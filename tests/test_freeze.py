"""Chạy lại Pha A với cùng quy tắc KHÔNG được ghi đè thời điểm chốt gốc (bằng chứng 'chốt trước khi nhìn nhãn')."""
from crs.audit import rules


def test_rerun_keeps_original_freeze_time(tmp_path, monkeypatch):
    cfg = {"paths": {"reports": str(tmp_path), "categorical_map": str(tmp_path / "cat.json")}}
    (tmp_path / "cat.json").write_text("{}", encoding="utf-8")
    stats = rules.pd.DataFrame([{"feature": "x", "dtype": "DOUBLE", "date_class": None, "coverage_train": 0.9,
                                 "neg_share_train": None, "missing_w_early": 0.1, "missing_w_late": 0.1,
                                 "missing_drift": 0.0}])
    monkeypatch.setattr(rules, "column_stats", lambda cfg, r: stats)
    rules.run_phase_a(cfg)
    first = (tmp_path / "audit_freeze.txt").read_text(encoding="utf-8").splitlines()[0]
    rules.run_phase_a(cfg)
    text = (tmp_path / "audit_freeze.txt").read_text(encoding="utf-8")
    assert text.splitlines()[0] == first and "Chạy lại lúc" in text
