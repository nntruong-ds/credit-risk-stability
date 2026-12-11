# Bước 7 — Challenger + so sánh 4 mô hình

Chạy lúc 2026-12-11 12:07. Dữ liệu đầy đủ 100%. Bước 7 khoá lúc 2026-12-11 12:02:30 — trước khi đọc valid (v2 point-in-time, lần đọc valid #14). Mọi mô hình học cuối trên tuần 0–59 (GBM: early stopping 0–51 → 52–59, rồi học lại với số cây × n(0–59)/n(0–51)). So sánh **hệ thống với hệ thống**: scorecard 19 biến, GBM 300 biến.

## Kết quả trên valid (tuần 60–74) — đọc 1 lần

| Mô hình | Biến | Gini valid (CI 95%) | Chênh vs LightGBM (paired CI) | Chênh vs scorecard (paired CI · CI theo tuần) | Metric ổn định Kaggle | Gini 52–59 | Gini học 0–59 | O/E | Slope | Số cây | Thời gian học |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scorecard (champion, 19 biến) | 19 | **0.582** (0.570–0.593) | -0.098 (-0.106…-0.090) | +0.000 (+0.000…+0.000 · +0.000…+0.000) | 0.554 | — | — | 1.15 | 0.96 | — | — |
| LightGBM | 300 | **0.680** (0.668–0.690) | +0.000 (+0.000…+0.000) | +0.098 (+0.090…+0.106 · +0.075…+0.111) | 0.641 | 0.668 | 0.795 | 0.97 | 1.00 | 777 | 464 s |
| LightGBM trên 19 biến scorecard (chẩn đoán) | 19 | **0.621** (0.609–0.631) | -0.059 (-0.065…-0.052) | +0.039 (+0.033…+0.045 · +0.027…+0.047) | 0.591 | 0.600 | 0.695 | 1.11 | 0.97 | 608 | 42 s |

**Challenger: `lgbm`** — giữ lựa chọn của v1 (decision log #22), không chọn lại. XGBoost/CatBoost không học lại ở v2; kết quả v1 của chúng: `reports/v1/benchmark_report.md`.

Metric ổn định Kaggle = trung bình Gini tuần + 88·min(0, độ dốc) − 0,5·độ lệch chuẩn phần dư (tuần ít ca vỡ nợ → nhiễu lớn ở mẫu 20%). CI theo tuần = rút lại cả tuần (rộng hơn, trung thực hơn CI theo hồ sơ).

## Bad rate theo decile rủi ro (1 = thấp nhất)

| Decile | Scorecard | LightGBM |
|---:|---:|---:|
| 1 | 0.27% | 0.12% |
| 2 | 0.46% | 0.31% |
| 3 | 0.86% | 0.48% |
| 4 | 1.17% | 0.70% |
| 5 | 1.56% | 1.14% |
| 6 | 2.50% | 1.70% |
| 7 | 3.28% | 2.77% |
| 8 | 4.67% | 4.41% |
| 9 | 7.71% | 6.86% |
| 10 | 14.04% | 18.02% |

## Hai mô hình bất đồng ở đâu (quintile rủi ro, 5 = rủi ro cao nhất)

| Scorecard \ LightGBM | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| **1** | 16,080 / 0.2% | 6,333 / 0.4% | 2,001 / 1.0% | 380 / 3.2% | 33 / 9.1% |
| **2** | 6,712 / 0.3% | 9,754 / 0.7% | 5,935 / 1.4% | 2,108 / 2.3% | 317 / 9.1% |
| **3** | 1,859 / 0.2% | 6,721 / 0.6% | 9,063 / 1.4% | 5,781 / 3.4% | 1,402 / 9.9% |
| **4** | 173 / 0.0% | 1,908 / 0.5% | 6,703 / 1.6% | 10,498 / 3.7% | 5,544 / 8.8% |
| **5** | 3 / 0.0% | 110 / 1.8% | 1,124 / 1.7% | 6,059 / 4.1% | 17,531 / 13.9% |

Ô = số hồ sơ / bad rate.

## Gini theo tháng

| Tháng | Vỡ nợ | Scorecard | LightGBM | LightGBM trên 19 biến scorecard |
|---|---:|---:|---:|---:|
| 2020-02 | 601 | 0.544 | 0.668 | 0.603 |
| 2020-03 | 2772 | 0.550 | 0.665 | 0.593 |
| 2020-04 | 179 | 0.523 | 0.612 | 0.576 |
| 2020-05 | 635 | 0.630 | 0.688 | 0.651 |
| 2020-06 | 346 | 0.656 | 0.695 | 0.662 |

## Lý do từ chối: scorecard vs LightGBM (20% hồ sơ valid có điểm scorecard tệ nhất, cấp nhóm)

- Trùng lý do số 1: **67%** (CI 67%–68%) trên 24,822 hồ sơ; nếu chọn ngẫu nhiên theo phân bố: 38%
- Phân bố lý do số 1 — scorecard: {'tre_han': 0.546, 'lich_su': 0.258, 'quan_he': 0.073, 'khoan_vay': 0.071, 'nhan_khau': 0.05, 'du_no': 0.001}
- Phân bố lý do số 1 — LightGBM: {'tre_han': 0.603, 'lich_su': 0.145, 'quan_he': 0.095, 'nhan_khau': 0.092, 'khoan_vay': 0.062, 'du_no': 0.003}
- Nhóm 'khác' chiếm 0% tổng |đóng góp| LightGBM trên train (0 biến) — kiểm trước khi đọc valid.

