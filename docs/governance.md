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

Each step was designed by 3–4 reviewer roles (validator, risk owner, ML engineer, …). A red-team pass then cut
scope, and every claim was checked against the data before it went into a report. AI assistance (Claude) was used
for code and review. The author ran every step and can explain each one.
