# Bước 8 — Hiệu chỉnh PD, thang hạng, cut-off

Chạy lúc 2026-12-10 18:07. Mẫu dev 20%. Bước 8 khoá lúc 2026-12-10 18:03:56 — trước khi đọc valid (v2 point-in-time, lần đọc valid #15).

## 1. Hiệu chỉnh (hình dạng đo trên valid, mức neo bình quân tuần 0–74)

| Mô hình | Slope valid (CI 95%) | Cách hiệu chỉnh | a | b | Mức neo | Gini trước → sau | O/E valid trước → sau | O/E train sau |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| scorecard | 0.97 (0.91–1.03) | intercept | +0.013 | 1.00 | 3.33% (8,959/269,170) | 0.581 → 0.581 | 1.13 → 1.11 | 0.99 |
| lgbm | 1.03 (0.98–1.08) | intercept | -0.001 | 1.00 | 3.33% (8,959/269,170) | 0.669 → 0.669 | 1.00 → 1.00 | 1.00 |

Hình: `reports/figures/08_reliability.png`. O/E valid sau hiệu chỉnh KHÔNG phải bằng chứng PD đúng: mức đã được neo vào 3.33% (tuần 0–74, trong đó valid chiếm ~9% số hồ sơ) trong khi valid vỡ nợ 3.60% (nếu mô hình không 'thấy' valid rủi ro hơn thì O/E ≈ 1.08).

## 2. Thang 8 hạng (dùng chung 2 mô hình) — valid

**scorecard**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 9.7% | 7 | 0.35% | 0.29% (0.13%–0.57%) | ✅ |
| 2 | 0.5%–0.9% | 15.5% | 18 | 0.70% | 0.47% (0.29%–0.72%) | ✅ |
| 3 | 0.9%–1.5% | 18.2% | 57 | 1.18% | 1.26% (0.96%–1.61%) | ✅ |
| 4 | 1.5%–2.5% | 18.7% | 105 | 1.95% | 2.25% (1.86%–2.71%) | ✅ |
| 5 | 2.5%–4.0% | 14.9% | 129 | 3.15% | 3.48% (2.93%–4.11%) | ✅ |
| 6 | 4.0%–7.0% | 11.9% | 211 | 5.25% | 7.09% (6.21%–8.05%) | — |
| 7 | 7.0%–12.0% | 6.8% | 205 | 9.05% | 12.04% (10.56%–13.65%) | — |
| 8 | 12.0%–100.0% | 4.4% | 167 | 18.50% | 15.35% (13.30%–17.58%) | — |

Thứ tự: bad rate tăng dần qua các hạng (đúng thứ tự). Hạng > 30% hồ sơ: không có. **Mức theo hạng: 3/8 hạng có PD ngoài CI Jeffreys** ([6, 7, 8]). Slope (một con số) không phát hiện được lệch theo đường cong; không hiệu chỉnh lại trên valid (sẽ là chọn theo valid) — công khai, kiểm lại từng hạng trên OOT (chỉ báo cáo).

**lgbm**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 13.9% | 6 | 0.35% | 0.17% (0.07%–0.36%) | ✅ |
| 2 | 0.5%–0.9% | 16.8% | 12 | 0.69% | 0.29% (0.16%–0.48%) | — |
| 3 | 0.9%–1.5% | 16.7% | 48 | 1.18% | 1.15% (0.86%–1.51%) | ✅ |
| 4 | 1.5%–2.5% | 15.9% | 69 | 1.95% | 1.74% (1.37%–2.18%) | ✅ |
| 5 | 2.5%–4.0% | 12.1% | 99 | 3.16% | 3.29% (2.70%–3.98%) | ✅ |
| 6 | 4.0%–7.0% | 11.1% | 161 | 5.28% | 5.80% (4.98%–6.72%) | ✅ |
| 7 | 7.0%–12.0% | 7.1% | 195 | 9.07% | 11.07% (9.67%–12.60%) | — |
| 8 | 12.0%–100.0% | 6.4% | 309 | 20.66% | 19.37% (17.49%–21.37%) | ✅ |

Thứ tự: bad rate tăng dần qua các hạng (đúng thứ tự). Hạng > 30% hồ sơ: không có. **Mức theo hạng: 2/8 hạng có PD ngoài CI Jeffreys** ([2, 7]). Slope (một con số) không phát hiện được lệch theo đường cong; không hiệu chỉnh lại trên valid (sẽ là chọn theo valid) — công khai, kiểm lại từng hạng trên OOT (chỉ báo cáo).

## 3. Cut-off theo lợi nhuận (scorecard quyết định)

- Giả định: margin 0.1, LGD 0.65 → **PD hoà vốn 13.3%**
- **Luật duy nhất: duyệt nếu điểm scorecard ≥ 541.5** (tương ứng PD < 13.3%; điểm làm tròn theo bin nên 69 hồ sơ valid được quyết định khác nếu dùng PD) → tỷ lệ duyệt valid **96.7%** (đầu ra, không chọn). Dữ liệu chỉ gồm khoản ĐÃ được duyệt, nên đây không phải tỷ lệ duyệt trên hồ sơ nộp vào.
- Bad rate nhóm duyệt 3.20% · nhóm từ chối 15.43%
- Vùng thẩm định thủ công (±2.5 điểm tỷ lệ duyệt): PD 10.1%–21.1%, 5.0% hồ sơ (1,247 hồ sơ, 172 vỡ nợ)
- Challenger LightGBM ở **cùng tỷ lệ duyệt**: PD < 17.4%
- Lợi nhuận kỳ vọng / tổng dư nợ: +0.077; kịch bản PD × 1,44: +0.068; thực tế trên valid: +0.068 (mọi con số lợi nhuận dựa trên margin/LGD GIẢ ĐỊNH)
- Lợi nhuận thực tế (nhãn valid) nằm trong 2% của mức cao nhất khi tỷ lệ duyệt từ 84% đến 99% → cut-off nên hiểu là **một khoảng chính sách**, không phải 'điểm tối ưu' (không chỉnh theo valid).

Hình: `reports/figures/08_profit_curve.png`. Bảng đầy đủ: `cutoff_curve.csv`.

### Độ nhạy margin × LGD (tỷ lệ duyệt tại PD hoà vốn)

| margin \ LGD | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 |
|---|---:|---:|---:|---:|---:|
| 0.03 | 87% | 83% | 79% | 76% | 72% |
| 0.05 | 94% | 91% | 89% | 87% | 85% |
| 0.08 | 97% | 96% | 95% | 93% | 92% |
| 0.10 | 98% | 98% | 96% | 95% | 94% |
| 0.15 | 99% | 99% | 99% | 98% | 97% |
| 0.20 | 100% | 99% | 99% | 99% | 99% |
