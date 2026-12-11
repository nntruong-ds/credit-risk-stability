# Bước 8 — Hiệu chỉnh PD, thang hạng, cut-off

Chạy lúc 2026-12-11 12:10. Dữ liệu đầy đủ 100%. Bước 8 khoá lúc 2026-12-11 12:07:41 — trước khi đọc valid (v2 point-in-time, lần đọc valid #15).

## 1. Hiệu chỉnh (hình dạng đo trên valid, mức neo bình quân tuần 0–74)

| Mô hình | Slope valid (CI 95%) | Cách hiệu chỉnh | a | b | Mức neo | Gini trước → sau | O/E valid trước → sau | O/E train sau |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| scorecard | 0.96 (0.93–0.98) | intercept | +0.014 | 1.00 | 3.28% (44,037/1,343,281) | 0.582 → 0.582 | 1.15 → 1.13 | 0.99 |
| lgbm | 1.00 (0.98–1.02) | intercept | -0.004 | 1.00 | 3.28% (44,037/1,343,281) | 0.680 → 0.680 | 0.97 → 0.97 | 1.00 |

Hình: `reports/figures/08_reliability.png`. O/E valid sau hiệu chỉnh KHÔNG phải bằng chứng PD đúng: mức đã được neo vào 3.28% (tuần 0–74, trong đó valid chiếm ~9% số hồ sơ) trong khi valid vỡ nợ 3.65% (nếu mô hình không 'thấy' valid rủi ro hơn thì O/E ≈ 1.11).

## 2. Thang 8 hạng (dùng chung 2 mô hình) — valid

**scorecard**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 10.9% | 37 | 0.35% | 0.27% (0.20%–0.37%) | ✅ |
| 2 | 0.5%–0.9% | 16.1% | 120 | 0.70% | 0.60% (0.50%–0.72%) | ✅ |
| 3 | 0.9%–1.5% | 18.0% | 262 | 1.18% | 1.17% (1.04%–1.32%) | ✅ |
| 4 | 1.5%–2.5% | 17.9% | 528 | 1.96% | 2.38% (2.18%–2.58%) | — |
| 5 | 2.5%–4.0% | 14.3% | 701 | 3.16% | 3.95% (3.67%–4.24%) | — |
| 6 | 4.0%–7.0% | 11.7% | 1017 | 5.24% | 7.01% (6.60%–7.43%) | — |
| 7 | 7.0%–12.0% | 6.6% | 907 | 9.01% | 11.04% (10.38%–11.73%) | — |
| 8 | 12.0%–100.0% | 4.5% | 961 | 18.78% | 17.21% (16.24%–18.22%) | — |

Thứ tự: bad rate tăng dần qua các hạng (đúng thứ tự). Hạng > 30% hồ sơ: không có. **Mức theo hạng: 5/8 hạng có PD ngoài CI Jeffreys** ([4, 5, 6, 7, 8]). Slope (một con số) không phát hiện được lệch theo đường cong; không hiệu chỉnh lại trên valid (sẽ là chọn theo valid) — công khai, kiểm lại từng hạng trên OOT (chỉ báo cáo).

**lgbm**

| Hạng | PD từ–đến | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI Jeffreys) | PD trong CI |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | 0.0%–0.5% | 21.9% | 62 | 0.28% | 0.23% (0.18%–0.29%) | ✅ |
| 2 | 0.5%–0.9% | 14.4% | 96 | 0.69% | 0.54% (0.44%–0.65%) | — |
| 3 | 0.9%–1.5% | 13.8% | 183 | 1.17% | 1.07% (0.93%–1.23%) | ✅ |
| 4 | 1.5%–2.5% | 13.0% | 303 | 1.95% | 1.87% (1.67%–2.09%) | ✅ |
| 5 | 2.5%–4.0% | 10.9% | 436 | 3.17% | 3.22% (2.93%–3.53%) | ✅ |
| 6 | 4.0%–7.0% | 11.0% | 719 | 5.30% | 5.27% (4.91%–5.66%) | ✅ |
| 7 | 7.0%–12.0% | 7.6% | 868 | 9.14% | 9.24% (8.67%–9.84%) | ✅ |
| 8 | 12.0%–100.0% | 7.4% | 1866 | 21.18% | 20.29% (19.48%–21.12%) | — |

Thứ tự: bad rate tăng dần qua các hạng (đúng thứ tự). Hạng > 30% hồ sơ: không có. **Mức theo hạng: 2/8 hạng có PD ngoài CI Jeffreys** ([2, 8]). Slope (một con số) không phát hiện được lệch theo đường cong; không hiệu chỉnh lại trên valid (sẽ là chọn theo valid) — công khai, kiểm lại từng hạng trên OOT (chỉ báo cáo).

## 3. Cut-off theo lợi nhuận (scorecard quyết định)

- Giả định: margin 0.1, LGD 0.65 → **PD hoà vốn 13.3%**
- **Luật duy nhất: duyệt nếu điểm scorecard ≥ 541.5** (tương ứng PD < 13.3%; điểm làm tròn theo bin nên 225 hồ sơ valid được quyết định khác nếu dùng PD) → tỷ lệ duyệt valid **96.4%** (đầu ra, không chọn). Dữ liệu chỉ gồm khoản ĐÃ được duyệt, nên đây không phải tỷ lệ duyệt trên hồ sơ nộp vào.
- Bad rate nhóm duyệt 3.13% · nhóm từ chối 17.78%
- Vùng thẩm định thủ công (±2.5 điểm tỷ lệ duyệt): PD 10.1%–21.1%, 5.0% hồ sơ (6,207 hồ sơ, 901 vỡ nợ)
- Challenger LightGBM ở **cùng tỷ lệ duyệt**: PD < 18.4%
- Lợi nhuận kỳ vọng / tổng dư nợ: +0.077; kịch bản PD × 1,44: +0.069; thực tế trên valid: +0.068 (mọi con số lợi nhuận dựa trên margin/LGD GIẢ ĐỊNH)
- Lợi nhuận thực tế (nhãn valid) nằm trong 2% của mức cao nhất khi tỷ lệ duyệt từ 86% đến 98% → cut-off nên hiểu là **một khoảng chính sách**, không phải 'điểm tối ưu' (không chỉnh theo valid).

Hình: `reports/figures/08_profit_curve.png`. Bảng đầy đủ: `cutoff_curve.csv`.

### Độ nhạy margin × LGD (tỷ lệ duyệt tại PD hoà vốn)

| margin \ LGD | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 |
|---|---:|---:|---:|---:|---:|
| 0.03 | 87% | 83% | 80% | 76% | 73% |
| 0.05 | 94% | 92% | 89% | 87% | 85% |
| 0.08 | 97% | 96% | 95% | 93% | 92% |
| 0.10 | 98% | 97% | 96% | 95% | 94% |
| 0.15 | 99% | 99% | 98% | 98% | 97% |
| 0.20 | 100% | 99% | 99% | 99% | 98% |
