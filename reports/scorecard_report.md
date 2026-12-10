# Scorecard champion (Bước 6)

Chạy lúc 2026-12-10 18:01. Mẫu dev 20%. WoE + logistic (optbinning), PDO 20, 600 điểm ≙ odds 50:1 (thang điểm, CHƯA phải PD đã hiệu chỉnh).

## Spec khoá trước khi đọc valid

```
Spec scorecard chốt lúc 2026-12-08 17:24:17 — trước khi đọc valid
sha256 scorecard_spec.json: e1bd045e8be96c916a0141c1f220310858aa744131301edbbd0d1d041579c0a3
Học lại (v2, dữ liệu point-in-time) lúc 2026-12-10 18:00:48: spec giữ nguyên, hash khớp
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
| 1 | `avgdpdtolclosure24_3658938P` | 0.286 | -0.309 | 15 | 5% | 2.35 |
| 2 | `cba1_mean_dpdmax_139P` | 0.279 | -0.504 | 21 | 7% | 2.05 |
| 3 | `pers1_mindays_birth_259D` | 0.107 | -0.577 | 18 | 6% | 1.74 |
| 4 | `prev1_mindays_reject_creationdate_885D` | 0.146 | -0.359 | 12 | 4% | 1.48 |
| 5 | `cba1_maxdays_dateofcredstart_739D` | 0.043 | -1.706 | 40 | 12% | 1.19 |
| 6 | `pmtnum_254L` | 0.034 | -1.050 | 16 | 5% | 1.05 |
| 7 | `cba1_max_numberofcontrsvalue_358L` | 0.044 | -0.908 | 14 | 4% | 1.55 |
| 8 | `days90_310L` | 0.109 | -0.687 | 20 | 6% | 1.16 |
| 9 | `prev1_first_education_1138M` | 0.054 | -0.288 | 5 | 2% | 1.39 |
| 10 | `pers1_first_education_927M` | 0.041 | -0.799 | 14 | 4% | 1.06 |
| 11 | `numinstpaidearly3d_3546850L` | 0.120 | -0.489 | 18 | 6% | 1.18 |
| 12 | `maxdpdtolerance_374P` | 0.172 | -0.455 | 18 | 6% | 2.06 |
| 13 | `cba1_max_overdueamountmax2_14A` | 0.211 | -0.587 | 22 | 7% | 2.23 |
| 14 | `cba1_mean_totalamount_996A` | 0.058 | -0.630 | 26 | 8% | 1.09 |
| 15 | `pers1_first_incometype_1044T` | 0.068 | -0.819 | 16 | 5% | 1.62 |
| 16 | `pers1_first_relationshiptoclient_642T` | 0.053 | -0.569 | 14 | 4% | 1.04 |
| 17 | `prev1_mean_tenor_203L` | 0.067 | -0.427 | 10 | 3% | 1.45 |
| 18 | `education_1103M` | 0.024 | -0.935 | 9 | 3% | 1.24 |
| 19 | `maxdbddpdtollast12m_3658940P` | 0.224 | -0.253 | 14 | 4% | 1.64 |

Biến chiếm > 30% biên độ điểm: không có. VIF lớn nhất 2.35 (ngưỡng 5).

## Kiểm đảo chiều WoE: train (0–59) vs valid — quy tắc viết trong spec trước khi đọc

- Biến đảo chiều: **không có** · dùng valid để chọn: **không**
- Biến có < 2 bin đủ 30 ca vỡ nợ ở valid (không so được thứ tự): 0

## Kết quả (Gini trên xác suất chưa làm tròn điểm)

| Tập | Gini (CI 95%) | O/E |
|---|---:|---:|
| Train tuần 0–59 | 0.568 (0.559–0.577) | 1.00 |
| Valid tuần 60–74 | **0.581** (0.552–0.609) | 1.13 |

Khoảng cách train–valid -0.013. Gini valid tính trên điểm đã làm tròn: 0.581. Tham chiếu (KHÔNG phải so sánh chính thức — paired CI ở Bước 7): LightGBM mặc định trên cùng bộ biến sau audit — xem `leakage_report.md` mục B4.

### Gini theo tháng

| Tập | Tháng | Hồ sơ | Vỡ nợ | Gini | O/E | Tin cậy |
|---|---|---:|---:|---:|---:|:---:|
| train | 2019-01 | 15,248 | 399 | 0.506 | 0.79 | ✅ |
| train | 2019-02 | 12,740 | 355 | 0.551 | 0.86 | ✅ |
| train | 2019-03 | 13,739 | 370 | 0.578 | 0.82 | ✅ |
| train | 2019-04 | 14,480 | 460 | 0.576 | 0.97 | ✅ |
| train | 2019-05 | 12,839 | 415 | 0.569 | 0.93 | ✅ |
| train | 2019-06 | 19,127 | 493 | 0.564 | 0.79 | ✅ |
| train | 2019-07 | 19,555 | 531 | 0.566 | 0.83 | ✅ |
| train | 2019-08 | 19,699 | 510 | 0.577 | 0.81 | ✅ |
| train | 2019-09 | 19,883 | 701 | 0.620 | 1.05 | ✅ |
| train | 2019-10 | 18,922 | 741 | 0.572 | 1.17 | ✅ |
| train | 2019-11 | 23,221 | 842 | 0.572 | 1.15 | ✅ |
| train | 2019-12 | 25,279 | 939 | 0.566 | 1.17 | ✅ |
| train | 2020-01 | 17,324 | 697 | 0.552 | 1.20 | ✅ |
| train | 2020-02 | 12,168 | 607 | 0.559 | 1.36 | ✅ |
| valid | 2020-02 | 2,684 | 116 | 0.532 | 1.21 | ✅ |
| valid | 2020-03 | 12,284 | 535 | 0.535 | 1.25 | ✅ |
| valid | 2020-04 | 1,644 | 38 | 0.447 | 0.82 | ✅ |
| valid | 2020-05 | 5,795 | 146 | 0.695 | 0.92 | ✅ |
| valid | 2020-06 | 2,539 | 64 | 0.697 | 0.91 | ✅ |

## Lý do từ chối trên valid — mốc so sánh nào?

Mốc đang dùng: **mean** (điểm trung bình quần thể train). Bỏ biến mất < 5 điểm.

| Mốc | Lý do số 1 phổ biến nhất (tỷ lệ hồ sơ) | Không có lý do |
|---|---|---:|
| mean (đang dùng) | `cba1_maxdays_dateofcredstart_739D` 16%; `cba1_max_overdueamountmax2_14A` 13%; `cba1_mean_dpdmax_139P` 12% | 7.2% |
| max (so với bin tốt nhất) | `cba1_maxdays_dateofcredstart_739D` 53%; `Không có thông tin về cba1_maxdays_dateofcredstart_739D` 14%; `cba1_mean_totalamount_996A` 12% | 0.0% |

