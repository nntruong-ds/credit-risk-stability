# Bước 8 — Hiệu chỉnh PD, thang hạng, cut-off

Chạy lúc 2026-12-10 15:07. Mẫu dev 20%. Bước 8 khoá lúc 2026-12-10 15:04:18 — trước khi đọc valid (lần #12).

## 1. Hiệu chỉnh (hình dạng đo trên valid, mức neo bình quân tuần 0–74)

| Mô hình | Slope valid (CI 95%) | Cách hiệu chỉnh | a | b | Mức neo | Gini trước → sau | O/E valid trước → sau | O/E train sau |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| scorecard | 0.97 (0.91–1.03) | intercept | +0.013 | 1.00 | 3.33% (8,959/269,170) | 0.581 → 0.581 | 1.12 → 1.11 | 0.99 |
| lgbm | 1.02 (0.97–1.07) | intercept | -0.002 | 1.00 | 3.33% (8,959/269,170) | 0.673 → 0.673 | 0.99 → 0.99 | 1.00 |

Hình: `reports/figures/08_reliability.png`. O/E valid sau hiệu chỉnh KHÔNG phải bằng chứng PD đúng: mức đã được neo vào 3,33% (tuần 0–74) trong khi valid vỡ nợ 3,60% (nếu mô hình không 'thấy' valid rủi ro hơn thì O/E ≈ 1,08). O/E của LightGBM ≈ 1 vì nhiều biến hơn nên tự nâng PD theo thành phần hồ sơ của valid.

## 2. Thang 8 hạng (dùng chung 2 mô hình) — valid

**scorecard**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 9.5% | 6 | 0.35% | 0.25% (0.11%–0.52%) | ✅ |
| 2 | 0.5%–0.9% | 15.4% | 17 | 0.70% | 0.44% (0.27%–0.69%) | — |
| 3 | 0.9%–1.5% | 18.4% | 57 | 1.18% | 1.24% (0.95%–1.60%) | ✅ |
| 4 | 1.5%–2.5% | 18.8% | 108 | 1.95% | 2.30% (1.90%–2.75%) | ✅ |
| 5 | 2.5%–4.0% | 14.8% | 126 | 3.16% | 3.42% (2.87%–4.05%) | ✅ |
| 6 | 4.0%–7.0% | 11.9% | 212 | 5.25% | 7.14% (6.26%–8.11%) | — |
| 7 | 7.0%–12.0% | 6.9% | 209 | 9.06% | 12.11% (10.63%–13.71%) | — |
| 8 | 12.0%–100.0% | 4.3% | 164 | 18.59% | 15.13% (13.09%–17.35%) | — |

Đơn điệu: bad rate tăng đều qua các hạng. Hạng > 30% hồ sơ: không có.

**lgbm**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 14.9% | 6 | 0.34% | 0.16% (0.07%–0.33%) | — |
| 2 | 0.5%–0.9% | 16.5% | 17 | 0.69% | 0.41% (0.25%–0.64%) | — |
| 3 | 0.9%–1.5% | 16.3% | 37 | 1.17% | 0.91% (0.65%–1.24%) | ✅ |
| 4 | 1.5%–2.5% | 15.6% | 79 | 1.94% | 2.03% (1.62%–2.51%) | ✅ |
| 5 | 2.5%–4.0% | 11.9% | 84 | 3.17% | 2.82% (2.27%–3.46%) | ✅ |
| 6 | 4.0%–7.0% | 11.2% | 179 | 5.28% | 6.40% (5.54%–7.35%) | — |
| 7 | 7.0%–12.0% | 6.9% | 193 | 9.06% | 11.25% (9.82%–12.81%) | — |
| 8 | 12.0%–100.0% | 6.6% | 304 | 20.78% | 18.46% (16.64%–20.39%) | — |

Đơn điệu: bad rate tăng đều qua các hạng. Hạng > 30% hồ sơ: không có.

## 3. Cut-off theo lợi nhuận (scorecard quyết định)

- Giả định: margin 0.1, LGD 0.65 → **PD hoà vốn 13.3%**
- Duyệt nếu PD scorecard < 13.3% ⇔ **điểm ≥ 541.5** → tỷ lệ duyệt valid **96.5%** (đầu ra, không chọn)
- Bad rate nhóm duyệt 3.19% · nhóm từ chối 15.00%
- Vùng thẩm định thủ công (±2.5 điểm tỷ lệ duyệt): PD 10.2%–21.3%, 5.0% hồ sơ (1,247 hồ sơ, 173 vỡ nợ)
- Challenger LightGBM ở **cùng tỷ lệ duyệt**: PD < 17.2%
- Lợi nhuận kỳ vọng / tổng dư nợ: +0.077; kịch bản PD × 1,44: +0.068; thực tế trên valid: +0.068 (mọi con số lợi nhuận dựa trên margin/LGD GIẢ ĐỊNH)

Hình: `reports/figures/08_profit_curve.png`. Bảng đầy đủ: `cutoff_curve.csv`.

### Độ nhạy margin × LGD (tỷ lệ duyệt tại PD hoà vốn)

| margin \ LGD | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 |
|---|---:|---:|---:|---:|---:|
| 0.03 | 87% | 83% | 79% | 76% | 72% |
| 0.05 | 94% | 91% | 89% | 87% | 84% |
| 0.08 | 97% | 96% | 95% | 93% | 92% |
| 0.10 | 98% | 98% | 96% | 95% | 94% |
| 0.15 | 99% | 99% | 98% | 98% | 97% |
| 0.20 | 100% | 99% | 99% | 99% | 99% |
