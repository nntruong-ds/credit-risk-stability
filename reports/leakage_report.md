# Leakage audit (Bước 5)

Chạy lúc 2026-12-08 08:28. Mẫu dev 20%. Quy tắc: `configs/leakage_rules.yaml`.

## Bằng chứng chốt quy tắc trước khi nhìn nhãn

```
Pha A chốt lúc 2026-12-08 02:58:46 — trước khi chạy Pha B (Pha B là lần đầu dùng nhãn)
sha256 leakage_rules.yaml: 46b7b966ef9e62860d01c18687044f9ea268569d66980aea7ca7b6e7c2f11623
sha256 audit_phase_a.csv: 2d5d7208364e0496217d43cd1e2c39ede0888b4b3785ad2f380353fb2ec457f8
days_lastapplicationdate_877D → prev1_mindays_creationdate_885D: khớp 100.0% (đạt)
days_lastrejectdate_50D → prev1_mindays_reject_creationdate_885D: khớp 100.0% (đạt)
```

## Waterfall số feature

| Sau quy tắc | Số feature |
|---|---:|
| Bắt đầu | 649 |
| R2 ngày cập nhật/xử lý | 631 |
| R3 sự kiện sau quyết định | 604 |
| R4 độ phủ train < 5% | 449 |
| R5 missing trôi > 30 điểm | 366 |
| R7 dấu hiệu gian lận → tầng quy tắc | 342 |
| B2 soi tay: đồng hồ lịch + R5 tính cả a55475b1 (manual_review.yaml) | 324 |
| B3 biến địa lý: drop | 315 |

R6: 11 cột đổi `a55475b1` → NaN: `lastapprcommoditycat_1041M`, `lastapprcommoditytypec_5251766M`, `lastcancelreason_561M`, `lastrejectcommoditycat_161M`, `lastrejectcommodtypec_5251769M`, `lastrejectreason_759M`, `lastrejectreasonclient_4145040M`, `previouscontdistrict_112M`, `pers1_first_education_927M`, `pers1_first_empladdr_district_926M`, `pers1_first_empladdr_zipcode_114M`

## B1 — AUC đơn biến > 0,75 (hoặc < 0,25) trên train: 0 cột

Không có cột nào.

## B2 — Adversarial validation trong train (tuần 0–14 vs 45–59): AUC 0.999

Top 20 biến giúp phân biệt hai giai đoạn (để soi tay, không tự động loại):

| Hạng | Feature | Loại ngày | Missing trôi |
|---:|---|---|---:|
| 1 | `cba1_ndist_financialinstitution_382M` |  | 21% |
| 2 | `cba1_n_rows` |  | 21% |
| 3 | `prev1_first_postype_4733339M` |  | 3% |
| 4 | `cba1_mean_overdueamountmaxdateyear_2T` |  | 13% |
| 5 | `cba1_max_overdueamountmaxdateyear_2T` |  | 13% |
| 6 | `cba1_max_numberofcontrsvalue_358L` |  | 21% |
| 7 | `cba1_mean_dpdmaxdateyear_596T` |  | 13% |
| 8 | `has_cb` |  | 0% |
| 9 | `days120_123L` |  | 22% |
| 10 | `monthsannuity_845L` |  | 3% |
| 11 | `pers1_mindays_empl_employedfrom_271D` | C_past_event | 5% |
| 12 | `numinstregularpaid_973L` |  | 3% |
| 13 | `numinstlsallpaid_934L` |  | 3% |
| 14 | `eir_270L` |  | 5% |
| 15 | `prev1_n_rows` |  | 3% |
| 16 | `cba1_maxdays_dateofcredstart_739D` | C_past_event | 13% |
| 17 | `taxv12_pmtaverage_A` |  | 1% |
| 18 | `days_datefirstoffer_1144D` | C_past_event | 1% |
| 19 | `pmtnum_254L` |  | 1% |
| 20 | `prev1_first_rejectreasonclient_4145042M` |  | 3% |

Soi tay → loại 18 cột (lý do trong `configs/manual_review.yaml`):

- `cba1_max_dpdmaxdateyear_596T` — năm dương lịch tuyệt đối của lần trễ hạn tệ nhất → đồng hồ thời gian, tăng đều theo ngày quyết định
- `cba1_mean_dpdmaxdateyear_596T` — năm dương lịch tuyệt đối của lần trễ hạn tệ nhất → đồng hồ thời gian, tăng đều theo ngày quyết định
- `cba1_max_overdueamountmaxdateyear_2T` — năm dương lịch tuyệt đối của lần trễ hạn tệ nhất → đồng hồ thời gian, tăng đều theo ngày quyết định
- `cba1_mean_overdueamountmaxdateyear_2T` — năm dương lịch tuyệt đối của lần trễ hạn tệ nhất → đồng hồ thời gian, tăng đều theo ngày quyết định
- `cba1_max_dpdmaxdatemonth_89T` — tháng dương lịch đi kèm cột năm ở trên; tách khỏi năm thì không còn nghĩa 'cách đây bao lâu'
- `cba1_mean_dpdmaxdatemonth_89T` — tháng dương lịch đi kèm cột năm ở trên; tách khỏi năm thì không còn nghĩa 'cách đây bao lâu'
- `cba1_max_overdueamountmaxdatemonth_365T` — tháng dương lịch đi kèm cột năm ở trên; tách khỏi năm thì không còn nghĩa 'cách đây bao lâu'
- `cba1_mean_overdueamountmaxdatemonth_365T` — tháng dương lịch đi kèm cột năm ở trên; tách khỏi năm thì không còn nghĩa 'cách đây bao lâu'
- `cba1_ndist_financialinstitution_382M` — R5 mở rộng: trường bureau A chưa điền (a55475b1) ở đầu train, nguồn bắt đầu điền từ ~tuần 20
- `cba1_first_financialinstitution_382M` — R5 mở rộng: trường bureau A chưa điền (a55475b1) ở đầu train, nguồn bắt đầu điền từ ~tuần 20
- `cba1_ndist_contractst_964M` — R5 mở rộng: cùng đợt đổi phiên bản bureau A như trên
- `cba1_first_contractst_964M` — R5 mở rộng: cùng đợt đổi phiên bản bureau A như trên
- `cba1_ndist_purposeofcred_874M` — R5 mở rộng: cùng đợt đổi phiên bản bureau A như trên
- `cba1_first_purposeofcred_874M` — R5 mở rộng: cùng đợt đổi phiên bản bureau A như trên
- `cba1_ndist_classificationofcontr_400M` — R5 mở rộng: cùng đợt đổi phiên bản bureau A như trên
- `prev1_ndist_postype_4733339M` — R5 mở rộng: loại điểm bán chỉ bắt đầu được ghi từ ~tuần 40
- `prev1_first_postype_4733339M` — R5 mở rộng: loại điểm bán chỉ bắt đầu được ghi từ ~tuần 40
- `days_datefirstoffer_1144D` — 36% giá trị là 2 ngày mặc định của hệ thống (03/04/2008, 29/10/2007) → 'số ngày trước quyết định' = đồng hồ

AUC adversarial sau khi loại: **0.998** (trước: 0.999). Vẫn gần 1 nghĩa là còn nhiều biến trôi nhẹ cộng dồn — không loại tiếp vì không có lý do quy trình; xử lý bằng theo dõi PSI/CSI (Bước 10) và đo Gini theo tuần (Bước 8).

## B3 — Ablation biến địa lý (học tuần 0–44, chấm tuần 45–59)

| Phương án | Gini học | Gini chấm (CI 95%) | Khoảng cách | Chênh so với giữ (CI 95%) | Chọn |
|---|---:|---:|---:|---:|:---:|
| keep | 0.922 | 0.577 (0.561–0.592) | 0.345 | +0.000 (+0.000–+0.000) |  |
| drop | 0.842 | 0.621 (0.607–0.636) | 0.221 | +0.045 (+0.033–+0.055) | ✅ |
| freq | 0.846 | 0.623 (0.609–0.639) | 0.223 | +0.047 (+0.036–+0.058) |  |

Quy tắc chọn: phương án đơn giản nhất (bỏ > tần suất > giữ) không thua 'giữ' quá 0.01 Gini.

## B4 — Smoke sau audit (chỉ báo cáo, không dùng để sửa quy tắc)

- 315 feature · Gini train **0.793** · Gini valid **0.668** (CI 0.643–0.689) · khoảng cách 0.125
- So với smoke Bước 4 (648 feature): Gini train 0,894 · valid 0,638 (CI 0,615–0,661) · khoảng cách 0,256

