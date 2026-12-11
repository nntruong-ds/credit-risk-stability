# Bước 10 — Giám sát: chạy lại (replay) tuần 60–91 với ngưỡng khoá từ train

> Ngưỡng: `configs/monitoring_spec.yaml`, tham chiếu tuần 1–59, khoá trong `reports/full/monitoring_freeze.txt` TRƯỚC khi chạy lại. k = 4/6 chọn sau khi xem tổng hợp X tuần 0–74 (không nhãn). Sự cố FPD đã biết từ Bước 2 → đây là **tái hiện**, không phải phát hiện. Số OOT có nhãn = số Bước 9, không phải bằng chứng mới.

## Lớp A — không cần nhãn (theo tuần)

Tham chiếu (train 1–59): duyệt trung bình 96.75%; tuần train có biến báo thiếu dữ liệu: {'vàng': 2} (trên 59 tuần — tỷ lệ báo nhầm kỳ vọng).

| Chỉ số | Tuần valid 60–74 không xanh | Tuần OOT 75–91 không xanh | Giá trị lớn nhất |
|---|---:|---:|---:|
| PSI điểm scorecard | 0 | 0 | 0.084 |
| PSI điểm LightGBM | 0 | 0 | 0.061 |
| Tỷ lệ duyệt | 0 | 0 | 97.9% |

**Biến báo đỏ vì thiếu dữ liệu** (16 biến; đầy đủ ở `monitoring_missing_flags.csv`):

| Biến | Tuần đầu | Tuần cuối | Số tuần đỏ | Thiếu ở train (μ) | Tuần lệch xa nhất |
|---|---:|---:|---:|---:|---:|
| `pers1_first_empl_employedtotal_800L` | 65 | 91 | 27 | 59.5% | 98.9% |
| `pers1_first_empl_industry_691L` | 65 | 91 | 27 | 60.0% | 98.9% |
| `pers1_maxdays_empl_employedfrom_271D` | 65 | 91 | 19 | 59.7% | 95.3% |
| `pers1_mindays_empl_employedfrom_271D` | 65 | 91 | 19 | 59.7% | 95.3% |
| `taxv12_pmtaverage_A` | 67 | 91 | 25 | 81.3% | 99.9% |
| `taxv12_pmtcount_L` | 67 | 91 | 25 | 81.1% | 99.9% |
| `posfpd10lastmonth_333P` | 76 | 91 | 16 | 1.8% | 100.0% |
| `posfpd30lastmonth_3976960P` | 76 | 84 | 9 | 6.0% | 100.0% |
| `posfstqpd30lastmonth_3976962P` | 76 | 84 | 9 | 9.2% | 100.0% |
| `paytype1st_925L` | 77 | 91 | 15 | 0.1% | 51.1% |
| `paytype_783L` | 77 | 91 | 15 | 0.1% | 51.1% |
| `maxdpdinstlnum_3546846P` | 81 | 81 | 1 | 56.0% | 41.6% |
| `typesuite_864L` | 85 | 91 | 7 | 71.1% | 88.6% |
| `pers1_first_relationshiptoclient_415T` | 91 | 91 | 1 | 60.9% | 41.2% |
| `pers1_first_relationshiptoclient_642T` | 91 | 91 | 1 | 60.9% | 41.2% |
| `pers1_mean_remitter_829L` | 91 | 91 | 1 | 60.9% | 41.2% |

**Đợt nhiều biến vàng cùng lúc** (thường chung một nguyên nhân — đọc theo nhóm, không theo từng biến):

- tuần 62: 97 biến, 51 biến `prev1_*`, lệch trung vị -9.8%
- tuần 68: 57 biến, 12 biến `prev1_*`, lệch trung vị -11.1%
- tuần 69: 52 biến, 12 biến `prev1_*`, lệch trung vị -9.7%
- tuần 79: 51 biến, 10 biến `prev1_*`, lệch trung vị -9.9%
- tuần 80: 105 biến, 61 biến `prev1_*`, lệch trung vị -9.7%
- tuần 81: 107 biến, 62 biến `prev1_*`, lệch trung vị -11.1%
- tuần 82: 107 biến, 62 biến `prev1_*`, lệch trung vị -10.7%
- tuần 83: 93 biến, 51 biến `prev1_*`, lệch trung vị -10.0%
- tuần 84: 91 biến, 50 biến `prev1_*`, lệch trung vị -9.1%
- tuần 89: 60 biến, 21 biến `prev1_*`, lệch trung vị -10.1%
- tuần 90: 102 biến, 62 biến `prev1_*`, lệch trung vị -9.5%

**CSI 19 biến scorecard theo tháng** — cao nhất: `pers1_first_relationshiptoclient_642T` 2020-10 0.286 (đỏ (tháng thiếu ngày)); `pers1_first_incometype_1044T` 2020-09 0.263 (đỏ); `pers1_first_incometype_1044T` 2020-10 0.256 (đỏ (tháng thiếu ngày)); `pers1_first_education_927M` 2020-10 0.244 (vàng (tháng thiếu ngày)); `days90_310L` 2020-06 0.206 (vàng)

## Lớp B — có nhãn (theo tháng; O/E chỉ tạm tính)

| Tháng | Giai đoạn | Mô hình | Vỡ nợ | Gini | Trạng thái | O/E (tạm tính) | Khuyến nghị |
|---|---|---|---:|---:|---|---:|---|
| 2020-02 | valid | scorecard | 601 | 0.544 | tháng thiếu ngày | 1.23 | không xét |
| 2020-02 | valid | lgbm | 601 | 0.668 | tháng thiếu ngày | 1.07 | không xét |
| 2020-03 | valid | scorecard | 2,772 | 0.550 | ổn | 1.29 | không làm gì |
| 2020-03 | valid | lgbm | 2,772 | 0.665 | ổn | 1.07 | không làm gì |
| 2020-04 | valid | scorecard | 179 | 0.523 | ổn | 0.78 | không làm gì |
| 2020-04 | valid | lgbm | 179 | 0.612 | ổn | 0.71 | không làm gì |
| 2020-05 | valid | scorecard | 635 | 0.630 | ổn | 0.83 | không làm gì |
| 2020-05 | valid | lgbm | 635 | 0.688 | ổn | 0.74 | không làm gì |
| 2020-06 | OOT+valid | scorecard | 1,128 | 0.629 | ổn | 0.88 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-06 | OOT+valid | lgbm | 1,128 | 0.699 | ổn | 0.81 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-07 | OOT | scorecard | 660 | 0.601 | ổn | 0.83 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-07 | OOT | lgbm | 660 | 0.700 | ổn | 0.75 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-08 | OOT | scorecard | 994 | 0.642 | ổn | 0.69 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-08 | OOT | lgbm | 994 | 0.720 | ổn | 0.64 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-09 | OOT | scorecard | 1,332 | 0.642 | ổn | 0.70 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-09 | OOT | lgbm | 1,332 | 0.726 | ổn | 0.67 | không làm gì — CHỜ (OOT: số Bước 9, không hành động) |
| 2020-10 | OOT | scorecard | 189 | 0.640 | tháng thiếu ngày | 0.66 | không xét |
| 2020-10 | OOT | lgbm | 189 | 0.738 | tháng thiếu ngày | 0.66 | không xét |

## Bảng quyết định (chỉ là khuyến nghị cho hội đồng; cần 2 tháng liên tiếp)

| | O/E trong [0,8; 1,2] | O/E ngoài |
|---|---|---|
| **Gini ổn** | không làm gì | O/E > 1,2: đề xuất xem xét hiệu chỉnh intercept; đổi cut-off phải qua hội đồng. O/E < 0,8: kiểm tra độ chín của nhãn trước, chưa làm gì |
| **Gini thấp (< 0,75·ref)** | điều tra dữ liệu / CSI; ứng viên học lại ở chu kỳ sau | báo hội đồng; cân nhắc xây lại mô hình |

O/E chưa bao giờ kích hoạt hành động: không có ngày vỡ nợ → không biết khi nào nhãn chín (`maturity_months: null`). Đổi champion sang LightGBM (khuyến nghị Bước 9): chạy song song (shadow) — LightGBM chấm mọi hồ sơ nhưng scorecard vẫn quyết định — cho tới khi có nhãn chín; báo cáo này đã có cột LightGBM để theo dõi.

Hình: `reports/full/figures/10_monitoring_timeline.png`.
