# Bước 7 — Challenger + so sánh 4 mô hình

Chạy lúc 2026-12-10 18:03. Mẫu dev 20%. Bước 7 khoá lúc 2026-12-10 18:02:48 — trước khi đọc valid (v2 point-in-time, lần đọc valid #14). Mọi mô hình học cuối trên tuần 0–59 (GBM: early stopping 0–51 → 52–59, rồi học lại với số cây × n(0–59)/n(0–51)). So sánh **hệ thống với hệ thống**: scorecard 19 biến, GBM 300 biến.

## Kết quả trên valid (tuần 60–74) — đọc 1 lần

| Mô hình | Biến | Gini valid (CI 95%) | Chênh vs LightGBM (paired CI) | Chênh vs scorecard (paired CI · CI theo tuần) | Metric ổn định Kaggle | Gini 52–59 | Gini học 0–59 | O/E | Slope | Số cây | Thời gian học |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scorecard (champion, 19 biến) | 19 | **0.581** (0.552–0.609) | -0.088 (-0.106…-0.072) | +0.000 (+0.000…+0.000 · +0.000…+0.000) | 0.487 | — | — | 1.13 | 0.97 | — | — |
| LightGBM | 300 | **0.669** (0.645–0.694) | +0.000 (+0.000…+0.000) | +0.088 (+0.072…+0.106 · +0.061…+0.106) | 0.565 | 0.639 | 0.832 | 1.00 | 1.03 | 259 | 52 s |
| LightGBM trên 19 biến scorecard (chẩn đoán) | 19 | **0.612** (0.583–0.639) | -0.058 (-0.073…-0.043) | +0.031 (+0.018…+0.043 · +0.019…+0.039) | 0.531 | 0.576 | 0.711 | 1.09 | 1.02 | 175 | 5 s |

**Challenger: `lgbm`** — giữ lựa chọn của v1 (decision log #22), không chọn lại. XGBoost/CatBoost không học lại ở v2; kết quả v1 của chúng: `reports/v1/benchmark_report.md`.

Metric ổn định Kaggle = trung bình Gini tuần + 88·min(0, độ dốc) − 0,5·độ lệch chuẩn phần dư (tuần ít ca vỡ nợ → nhiễu lớn ở mẫu 20%). CI theo tuần = rút lại cả tuần (rộng hơn, trung thực hơn CI theo hồ sơ).

## Bad rate theo decile rủi ro (1 = thấp nhất)

| Decile | Scorecard | LightGBM |
|---:|---:|---:|
| 1 | 0.28% | 0.16% |
| 2 | 0.40% | 0.24% |
| 3 | 0.64% | 0.28% |
| 4 | 1.40% | 0.84% |
| 5 | 1.72% | 1.44% |
| 6 | 2.57% | 1.64% |
| 7 | 2.89% | 2.81% |
| 8 | 3.93% | 4.01% |
| 9 | 8.58% | 7.94% |
| 10 | 13.63% | 16.67% |

## Hai mô hình bất đồng ở đâu (quintile rủi ro, 5 = rủi ro cao nhất)

| Scorecard \ LightGBM | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| **1** | 3,300 / 0.2% | 1,231 / 0.2% | 379 / 1.1% | 76 / 2.6% | 4 / 0.0% |
| **2** | 1,309 / 0.2% | 2,001 / 0.6% | 1,193 / 1.3% | 424 / 3.3% | 62 / 11.3% |
| **3** | 349 / 0.0% | 1,360 / 0.8% | 1,857 / 1.8% | 1,179 / 3.6% | 244 / 7.8% |
| **4** | 32 / 0.0% | 382 / 0.3% | 1,370 / 1.5% | 2,134 / 3.2% | 1,071 / 7.4% |
| **5** | — | 15 / 0.0% | 190 / 1.6% | 1,176 / 3.6% | 3,608 / 14.1% |

Ô = số hồ sơ / bad rate.

## Gini theo tháng

| Tháng | Vỡ nợ | Scorecard | LightGBM | LightGBM trên 19 biến scorecard |
|---|---:|---:|---:|---:|
| 2020-02 | 116 | 0.532 | 0.632 | 0.559 |
| 2020-03 | 535 | 0.535 | 0.644 | 0.572 |
| 2020-04 | 38 | 0.447 | 0.510 | 0.486 |
| 2020-05 | 146 | 0.695 | 0.744 | 0.718 |
| 2020-06 | 64 | 0.697 | 0.727 | 0.698 |

## Lý do từ chối: scorecard vs LightGBM (20% hồ sơ valid có điểm scorecard tệ nhất, cấp nhóm)

- Trùng lý do số 1: **69%** (CI 68%–71%) trên 4,990 hồ sơ; nếu chọn ngẫu nhiên theo phân bố: 41%
- Phân bố lý do số 1 — scorecard: {'tre_han': 0.592, 'lich_su': 0.231, 'nhan_khau': 0.066, 'khoan_vay': 0.062, 'quan_he': 0.048, 'du_no': 0.002}
- Phân bố lý do số 1 — LightGBM: {'tre_han': 0.605, 'lich_su': 0.143, 'nhan_khau': 0.11, 'quan_he': 0.095, 'khoan_vay': 0.043, 'du_no': 0.004}
- Nhóm 'khác' chiếm 0% tổng |đóng góp| LightGBM trên train (0 biến) — kiểm trước khi đọc valid.

