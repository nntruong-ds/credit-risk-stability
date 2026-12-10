# Bước 7 — Challenger + so sánh 4 mô hình

Chạy lúc 2026-12-09 04:04. Mẫu dev 20%. Bước 7 khoá lúc 2026-12-09 04:03:34 — trước khi đọc valid (lần #10). Mọi mô hình học cuối trên tuần 0–59 (GBM: early stopping 0–51 → 52–59, rồi học lại với số cây × n(0–59)/n(0–51)). So sánh **hệ thống với hệ thống**: scorecard 19 biến, GBM 310 biến.

## Kết quả trên valid (tuần 60–74) — đọc 1 lần

| Mô hình | Biến | Gini valid (CI 95%) | Chênh vs LightGBM (paired CI) | Chênh vs scorecard (paired CI) | Gini 52–59 | Gini học 0–59 | O/E | Slope | Số cây | Thời gian học |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scorecard (champion, 19 biến) | 19 | **0.581** (0.552–0.609) | -0.091 (-0.110…-0.075) | +0.000 (+0.000…+0.000) | — | — | 1.12 | 0.97 | — | — |
| LightGBM | 310 | **0.673** (0.648–0.696) | +0.000 (+0.000…+0.000) | +0.091 (+0.075…+0.110) | 0.644 | 0.848 | 0.99 | 1.02 | 296 | 56 s |
| XGBoost | 310 | **0.666** (0.640–0.690) | -0.007 (-0.014…+0.001) | +0.085 (+0.068…+0.104) | 0.638 | 0.833 | 0.99 | 0.99 | 570 | 106 s |
| CatBoost | 310 | **0.672** (0.645–0.696) | -0.001 (-0.012…+0.010) | +0.090 (+0.073…+0.107) | 0.642 | 0.746 | 0.99 | 1.05 | 2505 | 1534 s |
| LightGBM trên 19 biến scorecard (chẩn đoán) | 19 | **0.612** (0.582–0.638) | -0.061 (-0.077…-0.048) | +0.030 (+0.018…+0.043) | 0.576 | 0.717 | 1.09 | 1.01 | 186 | 5 s |

**Challenger được chọn: `lgbm`** — quy tắc khoá trước: chọn mô hình ĐẦU TIÊN theo order có Gini valid >= max(Gini 3 GBM) - margin (margin 0.01).

## Bad rate theo decile rủi ro (1 = thấp nhất)

| Decile | Scorecard | LightGBM |
|---:|---:|---:|
| 1 | 0.24% | 0.20% |
| 2 | 0.44% | 0.16% |
| 3 | 0.64% | 0.48% |
| 4 | 1.32% | 0.64% |
| 5 | 1.72% | 1.08% |
| 6 | 2.61% | 2.08% |
| 7 | 2.85% | 2.45% |
| 8 | 3.97% | 3.81% |
| 9 | 8.54% | 8.74% |
| 10 | 13.71% | 16.39% |

## Hai mô hình bất đồng ở đâu (quintile rủi ro, 5 = rủi ro cao nhất)

| Scorecard \ LightGBM | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| **1** | 3,277 / 0.2% | 1,253 / 0.3% | 375 / 0.8% | 81 / 3.7% | 4 / 0.0% |
| **2** | 1,307 / 0.2% | 1,987 / 0.7% | 1,180 / 1.3% | 439 / 2.5% | 76 / 10.5% |
| **3** | 370 / 0.0% | 1,326 / 0.8% | 1,876 / 1.8% | 1,150 / 3.7% | 267 / 8.6% |
| **4** | 36 / 0.0% | 407 / 0.2% | 1,350 / 1.8% | 2,105 / 2.8% | 1,091 / 7.9% |
| **5** | — | 16 / 0.0% | 208 / 1.9% | 1,214 / 3.4% | 3,551 / 14.4% |

Ô = số hồ sơ / bad rate.

## Gini theo tháng

| Tháng | Vỡ nợ | Scorecard | LightGBM | XGBoost | CatBoost | LightGBM trên 19 biến scorecard |
|---|---:|---:|---:|---:|---:|---:|
| 2020-02 | 116 | 0.531 | 0.633 | 0.607 | 0.622 | 0.555 |
| 2020-03 | 535 | 0.535 | 0.645 | 0.645 | 0.648 | 0.573 |
| 2020-04 | 38 | 0.445 | 0.529 | 0.522 | 0.544 | 0.477 |
| 2020-05 | 146 | 0.694 | 0.751 | 0.741 | 0.752 | 0.718 |
| 2020-06 | 64 | 0.700 | 0.734 | 0.716 | 0.721 | 0.703 |

## Lý do từ chối: scorecard vs LightGBM (20% hồ sơ valid có điểm scorecard tệ nhất, cấp nhóm)

- Trùng lý do số 1: **66%** (CI 65%–67%) trên 4,990 hồ sơ; nếu chọn ngẫu nhiên theo phân bố: 40%
- Phân bố lý do số 1 — scorecard: {'tre_han': 0.597, 'lich_su': 0.244, 'khoan_vay': 0.062, 'nhan_khau': 0.057, 'quan_he': 0.036, 'du_no': 0.004}
- Phân bố lý do số 1 — LightGBM: {'tre_han': 0.594, 'quan_he': 0.143, 'lich_su': 0.116, 'nhan_khau': 0.101, 'khoan_vay': 0.043, 'du_no': 0.003}
- Nhóm 'khác' chiếm 0% tổng |đóng góp| LightGBM trên train (0 biến) — kiểm trước khi đọc valid.

