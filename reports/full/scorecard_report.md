# Scorecard champion (Bước 6)

Chạy lúc 2026-12-11 11:52. Dữ liệu đầy đủ 100%. WoE + logistic (optbinning), PDO 20, 600 điểm ≙ odds 50:1 (thang điểm, CHƯA phải PD đã hiệu chỉnh).

## Spec khoá trước khi đọc valid

```
Spec scorecard chốt lúc 2026-12-08 17:24:17 — trước khi đọc valid
sha256 scorecard_spec.json: e1bd045e8be96c916a0141c1f220310858aa744131301edbbd0d1d041579c0a3
Học lại (v2, dữ liệu point-in-time) lúc 2026-12-10 18:00:48: spec giữ nguyên, hash khớp
Học lại (v2, dữ liệu point-in-time) lúc 2026-12-11 11:49:26: spec giữ nguyên, hash khớp
```

**Bản v2** (decision log #26): dữ liệu point-in-time; **không chọn lại biến** — waterfall và IV dưới đây là của lần chọn v1 (dữ liệu cũ); hệ số, điểm, Gini là của mô hình học lại trên v2. Bản v1: `reports/v1/`.

## Waterfall chọn biến (chọn trên tuần 0–44, kiểm trên tuần 45–59 — không dùng valid)

| Tầng | Còn lại |
|---|---:|
| Ứng viên sau Bước 5 | 310 |
| Độ phủ thật tuần 0–44 ≥ 5% | 307 |
| IV ≥ 0.02 | 143 |
| Ổn định 0–44 vs 45–59 | 130 |
| Tương quan WoE < 0.7 | 59 |
| Forward selection: K nhỏ nhất trong 0.005 Gini của đỉnh | 19 |
| Học lại trên tuần 0–59, bỏ biến sai dấu (0) | 19 |
| Sau kiểm đảo chiều trên valid (0 biến đảo) | 19 |

Đường forward selection: đỉnh Gini kiểm **0.554** ở K = 23; chọn K = **19** (Gini kiểm 0.552, CI 0.536–0.569). Biến có IV > 0.5: 0 (IV cao nhất 0.286, `avgdpdtolclosure24_3658938P`).

## Biến trong scorecard

| # | Biến | IV (0–44) | Hệ số | Biên độ điểm | % biên độ | VIF |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `avgdpdtolclosure24_3658938P` | 0.286 | -0.318 | 16 | 5% | 2.34 |
| 2 | `cba1_mean_dpdmax_139P` | 0.279 | -0.563 | 24 | 7% | 2.18 |
| 3 | `pers1_mindays_birth_259D` | 0.107 | -0.541 | 17 | 5% | 1.75 |
| 4 | `prev1_mindays_reject_creationdate_885D` | 0.146 | -0.394 | 13 | 4% | 1.50 |
| 5 | `cba1_maxdays_dateofcredstart_739D` | 0.043 | -1.704 | 40 | 12% | 1.20 |
| 6 | `pmtnum_254L` | 0.034 | -1.086 | 17 | 5% | 1.05 |
| 7 | `cba1_max_numberofcontrsvalue_358L` | 0.044 | -0.953 | 15 | 5% | 1.60 |
| 8 | `days90_310L` | 0.109 | -0.668 | 19 | 6% | 1.16 |
| 9 | `prev1_first_education_1138M` | 0.054 | -0.202 | 4 | 1% | 1.46 |
| 10 | `pers1_first_education_927M` | 0.041 | -0.848 | 14 | 4% | 1.06 |
| 11 | `numinstpaidearly3d_3546850L` | 0.120 | -0.491 | 21 | 6% | 1.21 |
| 12 | `maxdpdtolerance_374P` | 0.172 | -0.438 | 18 | 5% | 2.07 |
| 13 | `cba1_max_overdueamountmax2_14A` | 0.211 | -0.497 | 19 | 6% | 2.38 |
| 14 | `cba1_mean_totalamount_996A` | 0.058 | -0.601 | 25 | 8% | 1.10 |
| 15 | `pers1_first_incometype_1044T` | 0.068 | -0.880 | 18 | 5% | 1.62 |
| 16 | `pers1_first_relationshiptoclient_642T` | 0.053 | -0.590 | 15 | 5% | 1.04 |
| 17 | `prev1_mean_tenor_203L` | 0.067 | -0.453 | 11 | 3% | 1.47 |
| 18 | `education_1103M` | 0.024 | -0.818 | 7 | 2% | 1.24 |
| 19 | `maxdbddpdtollast12m_3658940P` | 0.224 | -0.270 | 16 | 5% | 1.64 |

Biến chiếm > 30% biên độ điểm: không có. VIF lớn nhất 2.38 (ngưỡng 5).

## Kiểm đảo chiều WoE: train (0–59) vs valid — quy tắc viết trong spec trước khi đọc

- Biến đảo chiều: **không có** · dùng valid để chọn: **không**
- Biến có < 2 bin đủ 30 ca vỡ nợ ở valid (không so được thứ tự): 0

## Kết quả (Gini trên xác suất chưa làm tròn điểm)

| Tập | Gini (CI 95%) | O/E |
|---|---:|---:|
| Train tuần 0–59 | 0.575 (0.571–0.579) | 1.00 |
| Valid tuần 60–74 | **0.582** (0.570–0.593) | 1.15 |

Khoảng cách train–valid -0.007. Gini valid tính trên điểm đã làm tròn: 0.582. Tham chiếu (KHÔNG phải so sánh chính thức — paired CI ở Bước 7): LightGBM mặc định trên cùng bộ biến sau audit — xem `leakage_report.md` mục B4.

### Gini theo tháng

| Tập | Tháng | Hồ sơ | Vỡ nợ | Gini | O/E | Tin cậy |
|---|---|---:|---:|---:|---:|:---:|
| train | 2019-01 | 75,529 | 1963 | 0.538 | 0.77 | ✅ |
| train | 2019-02 | 63,064 | 1727 | 0.554 | 0.85 | ✅ |
| train | 2019-03 | 69,147 | 1850 | 0.557 | 0.84 | ✅ |
| train | 2019-04 | 72,012 | 2121 | 0.590 | 0.92 | ✅ |
| train | 2019-05 | 64,594 | 2132 | 0.584 | 0.96 | ✅ |
| train | 2019-06 | 94,398 | 2431 | 0.592 | 0.81 | ✅ |
| train | 2019-07 | 97,566 | 2679 | 0.600 | 0.85 | ✅ |
| train | 2019-08 | 98,741 | 2639 | 0.602 | 0.85 | ✅ |
| train | 2019-09 | 98,706 | 3359 | 0.588 | 1.03 | ✅ |
| train | 2019-10 | 95,149 | 3663 | 0.572 | 1.17 | ✅ |
| train | 2019-11 | 115,845 | 4132 | 0.572 | 1.15 | ✅ |
| train | 2019-12 | 126,011 | 4352 | 0.576 | 1.10 | ✅ |
| train | 2020-01 | 86,750 | 3537 | 0.560 | 1.24 | ✅ |
| train | 2020-02 | 61,637 | 2919 | 0.559 | 1.33 | ✅ |
| valid | 2020-02 | 13,546 | 601 | 0.544 | 1.24 | ✅ |
| valid | 2020-03 | 60,748 | 2772 | 0.550 | 1.31 | ✅ |
| valid | 2020-04 | 8,289 | 179 | 0.523 | 0.79 | ✅ |
| valid | 2020-05 | 28,725 | 635 | 0.630 | 0.84 | ✅ |
| valid | 2020-06 | 12,824 | 346 | 0.656 | 0.98 | ✅ |

## Lý do từ chối trên valid — mốc so sánh nào?

Mốc đang dùng: **mean** (điểm trung bình quần thể train). Bỏ biến mất < 5 điểm.

| Mốc | Lý do số 1 phổ biến nhất (tỷ lệ hồ sơ) | Không có lý do |
|---|---|---:|
| mean (đang dùng) | `cba1_maxdays_dateofcredstart_739D` 16%; `cba1_mean_dpdmax_139P` 11%; `cba1_max_overdueamountmax2_14A` 10% | 8.2% |
| max (so với bin tốt nhất) | `cba1_maxdays_dateofcredstart_739D` 49%; `Không có thông tin về cba1_maxdays_dateofcredstart_739D` 14%; `cba1_mean_totalamount_996A` 12% | 0.0% |

