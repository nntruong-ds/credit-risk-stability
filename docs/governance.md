# Governance: how over-fitting to validation was prevented

Short version for reviewers. The full trail is in `reports/decision_log.md` (Vietnamese, 37 entries, each with the time
it was written and what was known at that moment).

## Protocol

1. **Time-based split.** Train weeks 0–59, valid 60–74, out-of-time (OOT) 75–91. No random split.
2. **Rules before labels.** Leakage/stability rules (`configs/leakage_rules.yaml`), the scorecard spec, the challenger
   selection rule, calibration rules and the OOT acceptance criteria were written and hash-locked **before** the labels
   they act on were read. Each valid read is logged (`reports/valid_usage_log.md`, 20 reads).
3. **One OOT read.** The analysis plan (`configs/oot_analysis_plan.yaml`) and criteria were committed to git and
   hash-locked. OOT was scored without labels (stage S1), then labels were joined once (S2). After S2 the code
   refuses to re-score. Only `src/crs/oot.py` and the label-free `src/crs/monitoring/oot_x.py` may read OOT; a test
   checks this by parsing the code (AST), not by grep.
4. **Re-estimate, not re-select.** The final run on 100 % of the data re-estimated the frozen choices (bins, weights,
   intercept, cut-off) with 8 numeric stop-checks written in advance (`reports/full/step8b_checks.csv`).
5. **Hash-checked artifacts.** Scoring (OOT, monitoring replay, API start-up) refuses to run if any locked file changed:
   `reports/full/{oot,monitoring,api,step8b}_freeze.txt`.

## Disclosures (things that went against the plan, and what was done)

| What | Where |
|---|---|
| The OOT default rate (2.07 %) was seen during EDA, before the criteria were written | decision log #26–27, `configs/oot_acceptance.yaml` v2 |
| A reproducibility check failed as written (float64 sums differ by 1e-15) and was redefined at float32 | #29 |
| OOT Gini came out above valid; investigated post hoc, verdict unchanged | #32, `reports/full/oot_posthoc.md` |
| Monitoring k = 4/6 chosen after viewing weeks 0–74 inputs (no labels); the FPD outage was known from EDA | #33 |
| Presentation-only fixes after a lock → re-locked with a note; thresholds' hash unchanged | `reports/full/monitoring_freeze.txt` |

## How the work was organised

Each step was reviewed from several perspectives (model validator, credit-risk owner, ML engineer), then given a
critical "red-team" pass to cut scope, and every claim was checked against the data before it went into a report.

## Commit references (old → new SHA)

On 2026-12-13 the git history was rewritten once to edit a commit message. **File contents, authors and commit
timestamps are unchanged**; only the SHAs changed. The lock files (`reports/full/*_freeze.txt`,
`reports/full/api_parity.md`) were written before that and still cite the old SHAs. Use this table to map them.
Each commit's timestamp is still the evidence that criteria were committed before results.

| Old SHA (cited in locks) | New SHA | Commit time (+07) | Commit |
|---|---|---|---|
| `09879ec` | `de9ba3b` | 2026-12-04 16:30 | Bước 0–1: môi trường, config và ingest DuckDB |
| `5dda8ef` | `8b5d207` | 2026-12-06 23:49 | EDA theo thời gian — số hồ sơ, default rate, missing theo tuần |
| `f148856` | `dfe5108` | 2026-12-08 02:24 | Bước 2: EDA theo thời gian — số hồ sơ, default rate, missing theo tuần |
| `7a125c2` | `151f58a` | 2026-12-08 02:30 | Fix EDA notebook |
| `d35193a` | `9ac6cab` | 2026-12-08 02:32 | Bước 3–4: feature engineering, chia tập theo thời gian, smoke test |
| `cfc6b19` | `3aeb1e5` | 2026-12-08 16:13 | Bước 5: leakage audit 2 pha (quy tắc chốt trước khi nhìn nhãn), 649 →  |
| `4037ae5` | `7374ee0` | 2026-12-10 14:47 | Bước 6: scorecard champion WoE + logistic (19 biến, spec khoá trước kh |
| `6421886` | `0c7311a` | 2026-12-10 16:45 | Bước 8: calibration + master scale + cut-off; giữ thời điểm khoá khi c |
| `3bfd20c` | `098cde8` | 2026-12-10 18:22 | Bước 8a: rà soát trước OOT → v2 point-in-time (lọc dòng depth 1, quy t |
| `c43423b` | `0aee475` | 2026-12-11 14:54 | Bước 8b + chuẩn bị Bước 9: chạy 100% dữ liệu, kế hoạch phân tích OOT k |
| `ac6ee80` | `fa9edd1` | 2026-12-11 16:28 | Bước 9: đọc OOT 1 lần — scorecard 0,629, LightGBM 0,715, cả hai ĐẠT; đ |
| `3863edc` | `4d23eff` | 2026-12-11 17:08 | Bước 10: giám sát 2 lớp — ngưỡng khoá từ train, replay tuần 60–91; PSI |
| `d260b95` | `57e2398` | 2026-12-11 17:42 | Bước 11: API chấm điểm demo — khuyến nghị theo luật đã khoá, lý do cho |
| `ad37e55` | `fde5821` | 2026-12-12 01:18 | Bước 12 + rà soát 2: model card, README tiếng Anh, CI, LICENSE; vá kho |
