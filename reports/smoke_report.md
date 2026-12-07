# Smoke test (Bước 4)

Chạy lúc 2026-12-07 15:27, 29s. LightGBM tham số mặc định. **Chỉ để kiểm tra pipeline**, không dùng con số này để chọn gì.

- Train: 244,224 hồ sơ · Valid: 24,946 hồ sơ · 648 feature
- Gini train: **0.894** · Gini valid: **0.638**
- ✅ Gini valid 0.638 nằm trong khoảng hợp lý [0.3, 0.85].

## Gini theo tuần (valid)

| Tuần | Hồ sơ | Vỡ nợ | Gini |
|---:|---:|---:|---:|
| 60 | 3,159 | 132 | 0.597 |
| 61 | 3,152 | 148 | 0.564 |
| 62 | 3,469 | 173 | 0.572 |
| 63 | 2,906 | 126 | 0.712 |
| 64 | 2,065 | 64 | 0.649 |
| 65 | 813 | 25 | 0.611 |
| 66 | 471 | 9 | 0.426 |
| 67 | 289 | 6 | 0.304 |
| 68 | 164 | 3 | 0.366 |
| 69 | 341 | 11 | 0.835 |
| 70 | 805 | 16 | 0.706 |
| 71 | 1,593 | 39 | 0.694 |
| 72 | 1,802 | 55 | 0.717 |
| 73 | 1,679 | 36 | 0.630 |
| 74 | 2,238 | 56 | 0.737 |

## Top 20 feature (gain)

| # | Feature | Gain |
|---:|---|---:|
| 1 | `pers1_first_registaddr_district_1083M` | 11,434 |
| 2 | `prev1_first_district_544M` | 9,513 |
| 3 | `pers1_first_contaddr_district_15M` | 8,768 |
| 4 | `previouscontdistrict_112M` | 8,743 |
| 5 | `pers1_first_contaddr_zipcode_807M` | 7,593 |
| 6 | `pers1_first_registaddr_zipcode_184M` | 7,552 |
| 7 | `avgdpdtolclosure24_3658938P` | 6,200 |
| 8 | `pers1_first_empladdr_district_926M` | 5,794 |
| 9 | `cba1_mean_dpdmax_139P` | 4,360 |
| 10 | `cba1_mean_dpdmaxdateyear_596T` | 3,822 |
| 11 | `prev1_mean_maxdpdtolerance_577P` | 2,816 |
| 12 | `cba1_mean_dpdmax_757P` | 2,567 |
| 13 | `cba1_mean_overdueamountmax_155A` | 2,318 |
| 14 | `price_1097A` | 1,850 |
| 15 | `pers1_mindays_birth_259D` | 1,741 |
| 16 | `cba1_mean_numberofoverdueinstlmax_1039L` | 1,471 |
| 17 | `pers1_mindays_empl_employedfrom_271D` | 1,371 |
| 18 | `days_lastrejectdate_50D` | 1,337 |
| 19 | `lastrejectreason_759M` | 1,322 |
| 20 | `pers1_first_incometype_1044T` | 1,218 |
