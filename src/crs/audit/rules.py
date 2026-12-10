"""Bước 5 — Pha A: áp quy tắc leakage (configs/leakage_rules.yaml) cho từng cột, KHÔNG dùng nhãn.

Chạy:  python -m crs.audit.rules        (hoặc `make audit-a`)
Đầu ra:
  reports/audit_phase_a.csv   — mỗi feature một dòng: loại cột ngày, % âm, độ phủ, missing trôi, hành động, lý do
  reports/audit_freeze.txt    — thời điểm + hash của quy tắc và kết quả Pha A (bằng chứng "chốt trước khi nhìn nhãn")
Chỉ đọc tuần train (0–59) và chỉ đọc X (không đọc cột target).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from crs.config import ROOT, load_config
from crs.features.build import META

RULES_PATH = ROOT / "configs" / "leakage_rules.yaml"
DAYS_PREFIX = re.compile(r"^(days_|[a-z0-9]+_(min|max)days_)")


def load_rules(path: Path = RULES_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def date_base(col: str) -> str | None:
    """Tên cột Kaggle gốc của một cột số ngày (bỏ tiền tố days_ / cba1_mindays_ …); None nếu không phải cột ngày."""
    return DAYS_PREFIX.sub("", col) if "days_" in col else None


def date_class(col: str, rules: dict) -> str | None:
    base = date_base(col)
    if base is None:
        return None
    if base in rules["date_classes"]["planned"]:
        return "A_planned"
    if base in rules["date_classes"]["metadata"]:
        return "B_metadata"
    return "C_past_event"


def column_stats(cfg: dict, rules: dict) -> pd.DataFrame:
    """Thống kê không dùng nhãn trên tuần train: độ phủ, % âm (cột ngày), missing theo 2 cửa sổ, mode của cột chữ."""
    f = cfg["paths"]["features"]
    lo, hi = cfg["split"]["train_weeks"]
    (a0, a1), (b0, b1) = rules["drift_windows"]
    con = duckdb.connect()
    schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()
    cols = [(n, t) for n, t, *_ in schema if n not in META]

    def one_row(exprs: list[str], where: str) -> dict:
        return con.execute(f"SELECT {', '.join(exprs)} FROM read_parquet('{f}') WHERE {where}").df().iloc[0].to_dict()

    train = f"WEEK_NUM BETWEEN {lo} AND {hi}"
    cover = one_row([f'avg(CASE WHEN "{c}" IS NOT NULL THEN 1.0 ELSE 0.0 END) AS "{c}"' for c, _ in cols], train)
    miss_a = one_row([f'avg(CASE WHEN "{c}" IS NULL THEN 1.0 ELSE 0.0 END) AS "{c}"' for c, _ in cols],
                     f"WEEK_NUM BETWEEN {a0} AND {a1}")
    miss_b = one_row([f'avg(CASE WHEN "{c}" IS NULL THEN 1.0 ELSE 0.0 END) AS "{c}"' for c, _ in cols],
                     f"WEEK_NUM BETWEEN {b0} AND {b1}")
    days = [c for c, _ in cols if date_base(c)]
    neg = one_row([f'avg(CASE WHEN "{c}" < 0 THEN 1.0 WHEN "{c}" IS NOT NULL THEN 0.0 END) AS "{c}"' for c in days], train)

    rows = []
    for c, t in cols:
        row = {"feature": c, "dtype": t, "date_class": date_class(c, rules),
               "coverage_train": cover[c], "neg_share_train": neg.get(c),
               "missing_w_early": miss_a[c], "missing_w_late": miss_b[c],
               "missing_drift": abs(miss_b[c] - miss_a[c])}
        if t == "VARCHAR":
            mode = con.execute(f"""SELECT "{c}" FROM read_parquet('{f}') WHERE {train} AND "{c}" IS NOT NULL
                                   GROUP BY 1 ORDER BY count(*) DESC LIMIT 1""").fetchone()
            row["mode_train"] = mode[0] if mode else None
        rows.append(row)
    con.close()
    return pd.DataFrame(rows)


def recompute_match(cfg: dict, static_col: str, new_col: str) -> float:
    """Tỷ lệ hồ sơ (static ≥ 0, new có dữ liệu) mà hai cột lệch nhau ≤ 1 ngày — chỉ dùng X, tuần train."""
    lo, hi = cfg["split"]["train_weeks"]
    return float(duckdb.sql(f"""
        SELECT avg(CASE WHEN abs("{static_col}" - "{new_col}") <= 1 THEN 1.0 ELSE 0.0 END)
        FROM read_parquet('{cfg["paths"]["features"]}')
        WHERE WEEK_NUM BETWEEN {lo} AND {hi} AND "{static_col}" >= 0 AND "{new_col}" IS NOT NULL
    """).fetchone()[0])


def decide(stats: pd.DataFrame, rules: dict, categorical_map: dict) -> pd.DataFrame:
    """Hành động Pha A cho từng cột, theo thứ tự ưu tiên R2 → R3 → R4 → R5 → R7."""
    actions, reasons, watch, placeholder = [], [], [], []
    fraud = tuple(rules["fraud_rule_prefixes"])
    for r in stats.itertuples():
        a, why = "keep", ""
        if r.date_class == "B_metadata":
            a, why = "drop", "R2 ngày cập nhật/xử lý dữ liệu"
        elif r.date_class == "C_past_event" and (r.neg_share_train or 0) > rules["past_event_max_negative_share"]:
            a, why = "drop", f"R3 sự kiện sau quyết định ({r.neg_share_train:.1%} âm)"
        elif r.coverage_train < rules["min_coverage_train"]:
            a, why = "drop", f"R4 độ phủ train {r.coverage_train:.1%}"
        elif r.missing_drift > rules["max_missing_drift"]:
            a, why = "drop", f"R5 missing trôi {r.missing_drift:.0%}"
        elif r.feature.startswith(fraud):
            a, why = "fraud_rule", "R7 dấu hiệu gian lận → tầng quy tắc"
        elif len(categorical_map.get(r.feature, [])) > rules["geo_max_categories"]:
            a, why = "geo_candidate", f"R7 {len(categorical_map[r.feature])} nhóm → ablation Pha B"
        actions.append(a)
        reasons.append(why)
        watch.append(rules["watch_missing_drift"] < r.missing_drift <= rules["max_missing_drift"])
        mode = getattr(r, "mode_train", None)
        placeholder.append(bool(mode == rules["placeholder_value"]
                                and (1 - r.coverage_train) < rules["placeholder_max_true_nan"]))
    out = stats.assign(action_a=actions, reason_a=reasons, watch_psi=watch, placeholder_to_nan=placeholder)
    return companions(out, rules)


def companions(audit: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """R3b (v2): cột ngày của một sự kiện bị R3 loại → loại luôn các cột mô tả cùng sự kiện."""
    r3 = set(audit.loc[audit["reason_a"].str.startswith("R3"), "feature"])
    for date_col, cols in rules.get("past_event_companions", {}).items():
        if date_col not in r3:
            continue
        hit = audit["feature"].isin(cols) & audit["action_a"].ne("drop")
        audit.loc[hit, "action_a"] = "drop"
        audit.loc[hit, "reason_a"] = f"R3b đi kèm sự kiện {date_col} (có thể sau quyết định)"
    return audit


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_phase_a(cfg: dict, rules_path: Path = RULES_PATH) -> pd.DataFrame:
    rules = load_rules(rules_path)
    kept = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    audit = decide(column_stats(cfg, rules), rules, kept)

    lines = []
    for static_col, new_col in rules["past_event_recomputed"].items():
        if static_col in set(audit["feature"]) and new_col in set(audit["feature"]):
            m = recompute_match(cfg, static_col, new_col)
            ok = m >= rules["recompute_min_match"]
            lines.append(f"{static_col} → {new_col}: khớp {m:.1%} ({'đạt' if ok else 'KHÔNG đạt'})")
            audit.loc[audit["feature"] == static_col, "reason_a"] += (
                f"; tính lại bằng {new_col} (khớp {m:.1%})" if ok else f"; bản tính lại chỉ khớp {m:.1%}")

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / "audit_phase_a.csv"
    audit.to_csv(out, index=False)
    freeze = reports / "audit_freeze.txt"
    hashes = f"sha256 {rules_path.name}: {sha256(rules_path)}\nsha256 {out.name}: {sha256(out)}\n"
    if freeze.exists() and hashes in freeze.read_text(encoding="utf-8"):
        # Chạy lại với cùng quy tắc → GIỮ thời điểm chốt gốc, chỉ ghi thêm một dòng xác nhận
        with freeze.open("a", encoding="utf-8") as fh:
            fh.write(f"Chạy lại lúc {datetime.now():%Y-%m-%d %H:%M:%S}: hash khớp bản chốt gốc\n")
    else:
        freeze.write_text(
            f"Pha A chốt lúc {datetime.now():%Y-%m-%d %H:%M:%S} — trước khi chạy Pha B (Pha B là lần đầu dùng nhãn)\n"
            + hashes + "\n".join(lines) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    cfg = load_config()
    audit = run_phase_a(cfg)
    print(audit["action_a"].value_counts().to_string())
    print(audit.groupby("action_a")["reason_a"].apply(lambda s: s.str.split(" ").str[0].value_counts().to_dict()))
    print(f"placeholder → NaN: {int(audit['placeholder_to_nan'].sum())} cột · theo dõi PSI: {int(audit['watch_psi'].sum())} cột")
    print(Path(cfg["paths"]["reports"], "audit_freeze.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
