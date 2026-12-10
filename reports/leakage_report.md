# Leakage audit (Bước 5)

Chạy lúc 2026-12-10 18:00. Mẫu dev 20%. Quy tắc: `configs/leakage_rules.yaml`. Bootstrap 500 lần.

## Bằng chứng chốt quy tắc trước khi nhìn nhãn

```
Pha A chốt lúc 2026-12-10 17:58:35 — trước khi chạy Pha B (Pha B là lần đầu dùng nhãn)
sha256 leakage_rules.yaml: 6e57e51a71b98b8f595ffc247f08c0d84b70dc999fb5542bfde6a5e9e26845ca
sha256 audit_phase_a.csv: d3ea60b3b4e4dffc34929c7cfcfb8566f4e65bfae0c086e3a2dbf8888c9c5898
days_lastapplicationdate_877D → prev1_mindays_creationdate_885D: khớp 99.7% (đạt)
days_lastrejectdate_50D → prev1_mindays_reject_creationdate_885D: khớp 99.8% (đạt)
Pha B chạy lúc 2026-12-10 18:00:36 với sha256 manual_review.yaml: 3be7ba1001fe6a05c58bbf13809eb7a66d43cc7a5a65b34778fd97ea84199495 (không đọc valid)
```

## Waterfall số feature

| Sau quy tắc | Số feature |
|---|---:|
| Bắt đầu | 649 |
| R2 ngày cập nhật/xử lý | 631 |
| R3 sự kiện sau quyết định | 606 |
| R3b cột đi kèm sự kiện sau quyết định | 595 |
| R4 độ phủ train < 5% | 439 |
| R5 missing trôi > 30 điểm | 356 |
| R7 dấu hiệu gian lận → tầng quy tắc | 332 |
| B2 soi tay: đồng hồ lịch + R5 tính cả a55475b1 (manual_review.yaml) | 312 |
| Chính sách: bỏ thuộc tính được bảo vệ (giới tính) | 309 |
| B3 biến địa lý: drop | 300 |

R6: 11 cột đổi `a55475b1` → NaN: `lastapprcommoditycat_1041M`, `lastapprcommoditytypec_5251766M`, `lastcancelreason_561M`, `lastrejectcommoditycat_161M`, `lastrejectcommodtypec_5251769M`, `lastrejectreason_759M`, `lastrejectreasonclient_4145040M`, `previouscontdistrict_112M`, `pers1_first_education_927M`, `pers1_first_empladdr_district_926M`, `pers1_first_empladdr_zipcode_114M`

## B1 — AUC đơn biến > 0,75 (hoặc < 0,25) trên train: 0 cột

Không có cột nào.

## B2 — Adversarial validation trong train (tuần 0–14 vs 45–59): AUC 0.999

Top 20 biến giúp phân biệt hai giai đoạn (để soi tay, không tự động loại):

| Hạng | Feature | Loại ngày | Missing trôi |
|---:|---|---|---:|
| 1 | `cba1_ndist_financialinstitution_382M` |  | 21% |
| 2 | `cba1_ndist_purposeofcred_874M` |  | 21% |
| 3 | `cba1_n_rows` |  | 21% |
| 4 | `prev1_first_postype_4733339M` |  | 3% |
| 5 | `cba1_mean_overdueamountmaxdateyear_2T` |  | 13% |
| 6 | `cba1_max_overdueamountmaxdateyear_2T` |  | 13% |
| 7 | `cba1_max_numberofcontrsvalue_358L` |  | 21% |
| 8 | `cba1_mean_dpdmaxdateyear_596T` |  | 13% |
| 9 | `has_cb` |  | 0% |
| 10 | `pers1_mindays_empl_employedfrom_271D` | C_past_event | 5% |
| 11 | `numinstregularpaid_973L` |  | 3% |
| 12 | `monthsannuity_845L` |  | 3% |
| 13 | `numinstlsallpaid_934L` |  | 3% |
| 14 | `eir_270L` |  | 5% |
| 15 | `prev1_n_rows` |  | 3% |
| 16 | `cba1_mindays_dateofcredstart_739D` | C_past_event | 13% |
| 17 | `taxv12_pmtaverage_A` |  | 1% |
| 18 | `pmtnum_254L` |  | 1% |
| 19 | `days_datefirstoffer_1144D` | C_past_event | 1% |
| 20 | `prev1_first_rejectreasonclient_4145042M` |  | 3% |

Soi tay → loại 20 cột (lý do trong `configs/manual_review.yaml`):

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
- `cba1_ndist_financialinstitution_591M` — đổi bảng mã: mã P204_66_73 (44% hồ sơ train) biến mất, mã mới b619fa46 xuất hiện từ ~tuần 52
- `cba1_first_financialinstitution_591M` — đổi bảng mã: mã P204_66_73 (44% hồ sơ train) biến mất, mã mới b619fa46 xuất hiện từ ~tuần 52

AUC adversarial sau khi loại: **0.998** (trước: 0.999). Vẫn gần 1 nghĩa là còn nhiều biến trôi nhẹ cộng dồn — không loại tiếp vì không có lý do quy trình; xử lý bằng theo dõi PSI/CSI (Bước 10) và đo Gini theo tuần (Bước 8).

## B3 — Ablation biến địa lý (học tuần 0–44, chấm tuần 45–59)

| Phương án | Gini học | Gini chấm (CI 95%) | Khoảng cách | Chênh so với giữ (CI 95%) | Chọn |
|---|---:|---:|---:|---:|:---:|
| keep | 0.920 | 0.568 (0.552–0.583) | 0.352 | +0.000 (+0.000–+0.000) |  |
| drop | 0.845 | 0.618 (0.604–0.633) | 0.227 | +0.051 (+0.041–+0.062) | ✅ |
| freq | 0.845 | 0.622 (0.609–0.636) | 0.223 | +0.054 (+0.045–+0.065) |  |

Quy tắc chọn: phương án đơn giản nhất (bỏ > tần suất > giữ) không thua 'giữ' quá 0.01 Gini.

## B4 — Smoke sau audit (chỉ báo cáo, không dùng để sửa quy tắc)

- 300 feature. **Không chạy** (bản v2, `--no-valid`): không đọc thêm valid; con số valid của v2 lấy ở Bước 6–8. Kết quả B4 của v1: `reports/v1/leakage_report.md`.

## B5 — Chi phí của việc bỏ thuộc tính được bảo vệ (học tuần 0–44, chấm tuần 45–59; không đọc valid)

Bỏ: `pers1_ndist_sex_738L`, `pers1_first_sex_738L`, `pers1_ndist_gender_992L` — lý do chính sách, không phải rò rỉ.

- Gini có giới tính 0.619 · không có 0.614 · chênh -0.005 (CI -0.011…+0.000)
- Bỏ biến không có nghĩa là hết chênh lệch giữa các nhóm (biến khác có thể thay thế); tỷ lệ duyệt và bad rate theo giới/tuổi được báo cáo ở Bước 9.

