# Giải thích challenger LightGBM (TreeSHAP) — chỉ trên valid, không dùng để chọn lại

Valid tuần 60–74: 124,132 hồ sơ. Đóng góp = `pred_contrib` của LightGBM (TreeSHAP, trên log-odds). Không đọc OOT; mô hình đã khoá ở 8b–9, file này chỉ mô tả.

## 15 biến LightGBM dựa vào nhiều nhất

| # | Biến | Nhóm | Gửi khách? | Trung bình \|SHAP\| |
|---:|---|---|:---:|---:|
| 1 | `cba1_maxdays_dateofcredstart_739D` | Độ dài lịch sử và số lần tra cứu tín dụng | có | 0.2001 |
| 2 | `pers1_first_incometype_1044T` | Thông tin nhân khẩu (chỉ dùng nội bộ) | **không** | 0.1814 |
| 3 | `pmtnum_254L` | Đặc điểm khoản vay đang xin | có | 0.1485 |
| 4 | `avgdpdtolclosure24_3658938P` | Lịch sử trễ hạn / nợ quá hạn | có | 0.1419 |
| 5 | `prev1_mindays_reject_creationdate_885D` | Quan hệ vay trước đây với Home Credit | có | 0.1272 |
| 6 | `annuity_780A` | Đặc điểm khoản vay đang xin | có | 0.1256 |
| 7 | `cba1_mean_residualamount_856A` | Dư nợ và số tiền vay hiện tại | có | 0.1195 |
| 8 | `cba1_n_rows` | Độ dài lịch sử và số lần tra cứu tín dụng | có | 0.1038 |
| 9 | `cba1_mean_dpdmax_139P` | Lịch sử trễ hạn / nợ quá hạn | có | 0.1030 |
| 10 | `cba1_mean_overdueamountmax_155A` | Lịch sử trễ hạn / nợ quá hạn | có | 0.0998 |
| 11 | `eir_270L` | Đặc điểm khoản vay đang xin | có | 0.0960 |
| 12 | `prev1_mean_maxdpdtolerance_577P` | Lịch sử trễ hạn / nợ quá hạn | có | 0.0950 |
| 13 | `cba1_max_numberofcontrsvalue_358L` | Độ dài lịch sử và số lần tra cứu tín dụng | có | 0.0853 |
| 14 | `cba1_mean_numberofoverdueinstlmax_1039L` | Lịch sử trễ hạn / nợ quá hạn | có | 0.0696 |
| 15 | `pers1_mindays_empl_employedfrom_271D` | Thông tin nhân khẩu (chỉ dùng nội bộ) | **không** | 0.0681 |

15 biến này chiếm 37% tổng |SHAP| của 300 biến.

## Tỷ trọng theo nhóm nghiệp vụ

| Nhóm | LightGBM (\|SHAP\|) | Scorecard (biên độ điểm) |
|---|---:|---:|
| Dư nợ và số tiền vay hiện tại | 11.3% | 7.6% |
| Đặc điểm khoản vay đang xin | 13.8% | 5.2% |
| Độ dài lịch sử và số lần tra cứu tín dụng | 18.8% | 22.5% |
| Thông tin nhân khẩu (chỉ dùng nội bộ) | 18.4% | 22.8% |
| Quan hệ vay trước đây với Home Credit | 16.7% | 13.7% |
| Lịch sử trễ hạn / nợ quá hạn | 20.9% | 28.3% |

Nhóm nhân khẩu (tuổi, học vấn, nơi ở… — không gửi khách): LightGBM 18.4% vs scorecard 22.8%. Cả HAI mô hình dựa khoảng 1/5 vào nhóm này (scorecard còn nhiều hơn) → là câu hỏi chính sách chung (tuổi, học vấn, thu nhập có được dùng không), không phải lý do riêng để giữ hay đổi champion.

## Lý do số 1 của 2 mô hình có trùng nhau? (20% hồ sơ điểm scorecard tệ nhất)

Trùng nhóm lý do số 1: **67%** trên 25,305 hồ sơ (bảng đủ: `reason_agreement_crosstab.csv`, chỉ số đếm theo nhóm — không lưu kết quả theo từng hồ sơ).

Hình: `reports/full/figures/12_lgbm_explain.png`.

Giới hạn: SHAP phân bổ dự đoán cho từng biến, **không** phải quan hệ nhân quả; biến tương quan chia nhau đóng góp.
