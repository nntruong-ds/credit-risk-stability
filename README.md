# credit-risk-stability — a consumer-loan PD model that holds up over time

[![tests](https://github.com/nntruong-ds/credit-risk-stability/actions/workflows/tests.yml/badge.svg)](https://github.com/nntruong-ds/credit-risk-stability/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue) ![license](https://img.shields.io/badge/license-MIT%20(code)-green)

**Problem.** Score consumer-loan applications so that the ranking stays reliable in *future* months, not just on a
random hold-out. Data: Kaggle [Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability)
(2024), ~30 tables, 1.53 M applications, 2019-01 → 2020-10.

**Approach.** DuckDB SQL features with point-in-time filters → leakage audit with rules fixed before seeing labels →
**WoE scorecard (champion, 19 variables)** vs **LightGBM (challenger, 300 features)** → calibration, 8-grade master
scale and profit-based cut-off → **one** pre-registered out-of-time test → monitoring replay → FastAPI demo.

| Gini (95 % CI by week) | Scorecard | LightGBM | Δ |
|---|---:|---:|---:|
| Validation, weeks 60–74 | 0.582 (0.555–0.611) | 0.680 (0.664–0.695) | +0.098 |
| **Out-of-time, weeks 75–91** (read once) | **0.629** (0.612–0.643) | **0.715** (0.700–0.727) | **+0.086** |
| Pass threshold, fixed in advance | ≥ 0.524 ✅ | ≥ 0.612 ✅ | |

![Weekly Gini on the out-of-time period](reports/full/figures/09_weekly_gini.png)

**Key findings**
- **Both models pass out-of-time; switching to LightGBM is recommended.** At the same cut-offs it swaps 2,363 approved
  applicants defaulting at 19.4 % for 3,297 defaulting at 8.8 %. Illustratively (valid, assumed margin/LGD) that is
  ≈ +5 bn VND profit per 1,000 bn disbursed. Recommended as a shadow run first, not an immediate switch.
- **OOT Gini beat validation; I documented why instead of re-tuning.** Validation contains high-default weeks.
- **Score PSI stayed green while 16 inputs broke** (an FPD source 100 % missing, employment fields 60 → 99 % missing).
  Monitoring has to watch inputs, not only the score.
- **The API reproduces the validated batch scores exactly** on 20,000 applications sent as JSON over HTTP.

**Limitations (honest).** Approved loans only, so there is no reject inference. The target is a short-horizon default
flag, **not a 12-month PD**. The PD *level* is off out-of-time (observed/expected 0.74; the ranking is intact),
likely because labels are immature; no recalibration was done on OOT. Margin and LGD are assumptions.
→ [**Model card**](MODEL_CARD.md) · [governance](docs/governance.md) · [step-by-step log (VI)](docs/steps_vi.md)

> **Tóm tắt (VI).** Mô hình PD cho vay tiêu dùng trên dữ liệu Kaggle Home Credit, chia theo thời gian. Scorecard 19 biến
> (champion) và LightGBM (challenger). Tiêu chí khoá trước, OOT đọc đúng 1 lần: Gini 0,629 và 0,715, cả hai đạt;
> khuyến nghị đổi sang LightGBM sau khi chạy bóng. Giám sát cho thấy PSI điểm không đủ để phát hiện dữ liệu hỏng. API demo
> khớp tuyệt đối với batch. Hạn chế: chỉ có khoản đã duyệt, không phải PD 12 tháng, mức PD lệch (O/E 0,74).

## Results in more detail

| Question | Answer | Report |
|---|---|---|
| Is the PD calibrated? | Shape yes (slope 1.05 / 1.09 OOT); level no (O/E 0.74 / 0.69) | [oot_report](reports/full/oot_report.md) |
| Is the score stable? | Score PSI vs train 0.045 / 0.002; income-type CSI amber, red in Sep-2020 | [monitoring](reports/full/monitoring_report.md) |
| Where is the cut-off? | Break-even PD 13.3 % ⇔ score ≥ 541.5; approval 96.4 % valid, 97.1 % OOT | [calibration](reports/full/calibration_report.md) |
| What drives LightGBM? | Credit-history length, income type, instalments, overdue history; agrees with the scorecard's top reason 67 % | [explain](reports/full/explain_lgbm.md) |
| What is it worth? | +5.1 bn VND per 1,000 bn (CI +3.4…+6.5), valid only, all assumptions | [business](reports/full/business_illustration.md) |
| Does the API match? | 0 mismatches on 20,000 rows; refuses to start on any hash change | [api_parity](reports/full/api_parity.md) |

## Run it

Tests need **no Kaggle data**: they build synthetic tables and a small scorecard/LightGBM on the fly.

```bash
pip install -r requirements.txt && make test PY=python     # ~30 s, 96 tests
```

<details><summary>Full pipeline (needs the Kaggle data, ~10 GB disk; peak RAM ≈ 6 GB)</summary>

```bash
make setup && make download          # .venv + Kaggle data (needs ~/.kaggle/kaggle.json and joining the competition)
make data features smoke audit       # DuckDB views → 649 SQL features → time split → leakage audit
make scorecard benchmark-train benchmark step8   # champion, challenger, calibration + cut-off (20 % dev sample)
make v2 full                         # point-in-time rebuild; one run on 100 % of the data (~20 min)
make oot-freeze oot                  # lock, then the single out-of-time read
make monitor-freeze monitor          # monitoring thresholds from train → replay weeks 60–91
make api-freeze api-parity serve     # lock reason reference, prove API = batch, serve http://127.0.0.1:8000
make explain business                # TreeSHAP for LightGBM (valid), VND illustration (valid)
```
</details>

## Repository map

`sql/` feature SQL · `src/crs/` pipeline (features, audit, models, business, monitoring, serving) · `configs/` every
rule and threshold (locked files) · `reports/` generated reports (`full/` = 100 % data, root = 20 % dev sample,
`v1/` = before the point-in-time fix) · `tests/` 96 tests on synthetic data · `notebooks/` EDA.

Data © Home Credit / Kaggle — not included and not redistributed: no raw rows, no per-application predictions, no models
trained on it. Code under the [MIT license](LICENSE). Detailed reports are in Vietnamese.
