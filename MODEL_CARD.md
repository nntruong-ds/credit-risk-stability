# Model card — consumer-loan PD scorecard (champion) and LightGBM (challenger)

Portfolio project on public Kaggle data. **Not a production model, not any bank's model.** Every number below links to a
generated report (see [Sources](#9-sources-every-number-traces-to-a-file)); detailed reports are in Vietnamese.

## 1. Model identity

| | Champion | Challenger |
|---|---|---|
| Model | WoE scorecard: 19 variables, logistic regression (optbinning 0.21.0) | LightGBM 4.7.0, 300 features, 777 trees |
| Output | score (PDO 20), probability of default, grade 1–8, approve/decline recommendation | PD (shadow only — logged, never returned) |
| Decision rule (frozen) | approve iff score ≥ 541.5 ⇔ calibrated PD ≤ 13.3% (break-even PD) | — |
| Status | in use in the demo API | **recommended** to replace the champion after a shadow run; not approved |
| Version | artifacts hash-locked at the single out-of-time read (`reports/full/oot_freeze.txt`) | same |

## 2. Intended use — and what this model is NOT

**Intended:** rank-order applicants of a consumer-loan product by default risk at the application decision; support a
human credit decision with a recommendation, grade, reasons and data-quality flags.

**Not:**
- **not a 12-month or lifetime PD.** The Kaggle target is a short-horizon default flag with an unpublished performance
  window. Using it for IFRS 9 staging/ECL would first require re-defining the target and recalibrating;
- **not an LGD/EAD model.** Margin (0.10) and LGD (0.65) in the cut-off are assumptions;
- **not validated on the through-the-door population.** The data contain approved loans only (no reject inference);
- **not a decision engine.** The API returns a recommendation; a person decides;
- **not tuned to any bank's customers or products.** The data origin country is not published.

## 3. Data

| | |
|---|---|
| Source | Kaggle *Home Credit – Credit Risk Model Stability* (2024): ~30 tables, 1,526,659 applications, decisions 2019-01 → 2020-10-05 |
| Split (by time, `WEEK_NUM`) | train weeks 0–59 (1,219,149) · valid 60–74 (124,132) · **out-of-time (OOT) 75–91 (183,378; read once)** |
| Default rate | train 3.24 % · valid 3.65 % · OOT 2.16 % |
| Features | 649 aggregated SQL features (DuckDB) → leakage/stability audit with rules fixed before looking at labels → 300 |
| Point-in-time | history rows dated on/after the decision are dropped (strict `<`), and so are their companion columns |
| Policy exclusions | 3 gender columns removed (Gini cost −0.002); gender kept only for monitoring approval rates |
| Known data issues | first-payment-default (FPD) inputs 100 % missing in weeks 77–79; employment inputs 60 % → 99 % missing from week 65; a bureau code table changed around week 52 (PSI 3.37, variable dropped) |

## 4. Methodology (why these choices)

- **Scorecard champion**: optimal binning + WoE + logistic regression; variables chosen on train weeks 0–44 and checked
  on 45–59 (IV, stability, correlation, forward selection); smallest model within 0.005 Gini of the peak. Explainable
  per applicant: reason codes = points lost vs the train-average applicant.
- **LightGBM challenger**: same 300 features, early stopping inside train (0–51 → 52–59), refit on 0–59. Chosen over
  XGBoost/CatBoost by a rule written before reading valid.
- **Calibration**: the shape is measured on valid (slope 0.96 / 1.00, so intercept-only); the level is anchored to the
  weeks 0–74 default rate (3.28 %). No isotonic/Platt — a level shift should not change the ranking.
- **Cut-off**: break-even PD = margin / (margin + LGD) = 13.3 %; 8-grade master scale shared by both models; a
  ±2.5 pp manual-review band around the cut-off (information only).

## 5. Performance

| | Scorecard | LightGBM | LightGBM − scorecard |
|---|---:|---:|---:|
| Gini, valid (95 % CI by week) | 0.582 (0.555–0.611) | 0.680 (0.664–0.695) | +0.098 (+0.075…+0.111) |
| **Gini, OOT** (CI by week) | **0.629** (0.612–0.643) | **0.715** (0.700–0.727) | **+0.086** (+0.079…+0.094) |
| OOT acceptance (pass if ≥ 0.90 × valid Gini) | pass (≥ 0.524) | pass (≥ 0.612) | — |
| Kaggle stability metric, OOT | 0.605 | 0.696 | — |
| Calibration slope, OOT | 1.05 | 1.09 | — |
| O/E, OOT (observed / predicted defaults) | 0.74 | 0.69 | — |
| Score PSI, OOT vs train | 0.045 | 0.002 | — |
| Approval at the frozen cut-off, OOT | 97.1 % | 97.6 % | — |

**Champion vs challenger on OOT (swap set):** at the frozen cut-offs LightGBM approves 3,297 applicants the
scorecard declines (default rate 8.8 %) and declines 2,363 the scorecard approves (19.4 %): −10.6 pp (CI −12.4…−8.6).
All four pre-written switch conditions were met → **switch recommended**, conditional on a shadow run.

**Illustration in VND (valid only; all assumptions):** at the same approval rate, per 1,000 bn VND disbursed,
LightGBM's realised profit is **+5.1 bn VND** higher (95 % CI by week +3.4…+6.5); positive under every tested
margin (0.06–0.14) × LGD (0.45–0.85) combination.

**OOT Gini is higher than valid.** This was investigated, not re-tuned. Valid includes weeks 60–64 with a 4.6 %
default rate and a lower Gini; from week 65 the scorecard Gini (0.624) already matches OOT. For LightGBM, about
+0.03 remains unexplained. Weeks with lower default rates tend to have higher Gini, which is consistent with
immature labels (early defaults are easier to rank). This was a post-hoc analysis and does not change the verdict.

## 6. Limitations and assumptions (read before using any number)

1. **PD level is off on OOT**: O/E 0.74 and 8/8 grades outside the Jeffreys 95 % CI. The rank order is intact (bad rate
   rises monotonically from 0.15 % in grade 1 to 13.8 % in grade 8). The cause is likely label immaturity, but it cannot be
   separated from a real change in risk. No recalibration was done on OOT; recommend recalibrating the intercept once vintages mature.
2. **Selection bias**: approved loans only → Gini may be optimistic for the through-the-door population.
3. **Under-25 segment**: OOT Gini 0.45, O/E 1.14 (risk under-estimated) — flagged for monitoring; no age-specific cut-off.
4. **Demographic reliance**: both models rely on the internal-only demographic group (age, education, income type):
   scorecard 22.8 % of the points range, LightGBM 18.4 % of |SHAP|. Whether these may be used is a policy question.
5. **Challenger inputs**: all 16 inputs with data outages during monitoring feed LightGBM, none feed the scorecard.
6. **No raw-to-feature pipeline**: the API scores pre-aggregated features; the models are not in git (data terms).
7. **Assumed economics**: margin, LGD and the 1,000 bn VND book are illustrative.

## 7. Explainability

- **Scorecard**: points table per variable/bin; reason codes per applicant. Customer-facing reasons exclude the
  demographic group and are deduplicated by business group.
- **LightGBM**: TreeSHAP on valid. The top drivers are credit-history length, income type, number of instalments,
  overdue history and previous rejection. The top-1 reason group agrees with the scorecard for **67 %** of the worst 20 %
  of applicants. SHAP attributes the prediction; it is not causal.

## 8. Implementation and monitoring

- **Out-of-time protocol**: acceptance criteria and analysis plan were committed (git) and hash-locked before scoring.
  OOT was scored without labels, then labels were joined once. Re-scoring after that is refused by code.
- **API (demo)**: FastAPI `/score` returns the champion's recommendation, `manual_review`, internal and customer
  reasons, and data-quality flags. It refuses to start if any model/config/reason file differs from its locked hash.
  On 20,000 valid applications sent as JSON over HTTP it matches the batch scores exactly (0 mismatches, PD diff 0).
- **Monitoring (replayed weeks 60–91; thresholds from train only)**: weekly missing rate of 300 inputs
  (μ ± 4σ / 6σ), approval rate, score PSI; monthly CSI, Gini and O/E (O/E displayed, never actioned — label maturity
  unknown). Finding: **score PSI never exceeded 0.10 while 16 inputs went red** → input monitoring is required, not
  only score PSI. The FPD outage was known from EDA, so the replay reproduces it rather than "detects" it.
- **Decision table** (recommendations to a committee, two consecutive months): Gini < 0.75 × reference → investigate
  data/CSI and consider retraining; O/E outside [0.8, 1.2] on mature data → review an intercept recalibration.

## 9. Sources (every number traces to a file)

| Numbers | File |
|---|---|
| Valid Gini/CI, slopes, anchor, cut-off, approval | `reports/full/step8b_report.md`, `reports/full/calibration_report.md` |
| OOT Gini/CI, swap set, O/E, grades, PSI/CSI, segments, Kaggle metric | `reports/full/oot_report.md` |
| Why OOT Gini > valid | `reports/full/oot_posthoc.md` |
| Monitoring replay | `reports/full/monitoring_report.md` |
| API parity | `reports/full/api_parity.md` |
| SHAP / reason agreement | `reports/full/explain_lgbm.md` |
| VND illustration | `reports/full/business_illustration.md` |
| Every decision, with timestamps and what was known at the time | `reports/decision_log.md` |

Governance details (locks, read logs, protocol) are in [docs/governance.md](docs/governance.md). This model card is
inspired by model-risk practice (e.g. US Fed SR 11-7) and the Hugging Face model card template; it does not claim
compliance with any regulation.
