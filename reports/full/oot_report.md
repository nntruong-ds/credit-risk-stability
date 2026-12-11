# Bước 9 — Kiểm định ngoài thời gian (OOT): lần đọc duy nhất

Dữ liệu đầy đủ, tuần 75–91: **183,378 hồ sơ**, **3,957 ca vỡ nợ**. Tiêu chí: `configs/oot_acceptance.yaml` v2 + `reports/full/oot_ref.json` + `configs/oot_analysis_plan.yaml`, khoá trước khi chấm (decision log #31).

```
=== KHOÁ lúc 2026-12-11 16:07:04 — TRƯỚC khi chấm OOT
git HEAD c43423b67d8c54e17b6ec5e64894927ef2cd3518 (commit 2026-12-11T14:54:31+07:00)
S2 ghép nhãn lúc 2026-12-11 16:07:30: sha256 data/interim/full/preds_oot.parquet: 94543c0b71a615c2b28a3f3a37c8fa811767a0ba4d3515ad78b5e19ecb4d8f63
```

## 1. Kết luận một cái nhìn

| Mô hình | Gini OOT (CI hồ sơ · CI tuần) | Giữ được so với valid | Gini | Theo tháng | Slope | **Tổng** |
|---|---:|---:|:---:|:---:|:---:|:---:|
| Scorecard (champion) | **0.629** (0.617–0.642 · 0.612–0.643) | 108% của 0.582 | ✅ ĐẠT | ✅ ĐẠT | 1.05 ✅ ĐẠT | **✅ ĐẠT** |
| LightGBM (challenger) | **0.715** (0.705–0.725 · 0.700–0.727) | 105% của 0.680 | ✅ ĐẠT | ✅ ĐẠT | 1.09 ✅ ĐẠT | **✅ ĐẠT** |

Phân loại theo giá trị điểm (đúng như yaml viết); CI chỉ để ghi chú.

## 2. Champion hay challenger?

- Chênh Gini LightGBM − scorecard: **+0.086** (CI theo hồ sơ +0.078…+0.094; CI theo tuần +0.079…+0.094)
- Ở cut-off đã khoá: scorecard duyệt 97.1%, LightGBM duyệt 97.6%
- Swap-set: LightGBM duyệt thêm 3,297 hồ sơ scorecard từ chối (bad rate 8.83%); từ chối 2,363 hồ sơ scorecard duyệt (bad rate 19.38%); chênh -10.56% (CI -12.39%…-8.59%)

| Điều kiện (đủ cả 4 mới khuyến nghị đổi) | Đạt? |
|---|:---:|
| C1 LightGBM không 'trượt' | ✅ |
| C2 cận dưới CI theo hồ sơ của chênh Gini ≥ 0,02 (+0.078) | ✅ |
| C3 cận trên CI chênh bad rate swap < 0 (-8.59%) | ✅ |
| C4 cận dưới CI theo tuần của chênh Gini ≥ 0,02 (+0.079) | ✅ |

**Khuyến nghị đổi sang LightGBM — chỉ là khuyến nghị, kèm chi phí giải thích (19 biến → 300 biến, lý do từ chối theo nhóm).**

## 3. Mức PD (O/E) và độ chín của nhãn — chỉ báo cáo

| Mô hình | O/E OOT (PD sản xuất) | O/E tuần 75–83 | O/E tuần 84–91 | Tỷ số cuối/đầu (CI) |
|---|---:|---:|---:|---:|
| Scorecard (champion) | 0.74 | 0.82 | 0.70 | 0.85 (0.79–0.90) |
| LightGBM (challenger) | 0.69 | 0.75 | 0.66 | 0.87 (0.82–0.93) |

Tỷ lệ vỡ nợ OOT tổng đã biết từ Bước 2 (dự kiến O/E ≈ 0,62) → O/E không nói gì về chất lượng mô hình. Kế hoạch: **không hiệu chỉnh lại trên OOT**; nếu O/E ngoài [0,8; 1,2] thì chỉ khuyến nghị hiệu chỉnh intercept cho chu kỳ sau. Nếu O/E nửa sau thấp hơn nửa đầu: phù hợp với giả thuyết nhãn chưa chín; không tách được khỏi thay đổi thật của rủi ro.

## 4. Kinh doanh ở cut-off đã khoá (margin, LGD là GIẢ ĐỊNH)

| Mô hình | Tỷ lệ duyệt | Bad rate duyệt | Bad rate từ chối | Lợi nhuận kỳ vọng / EAD | PD × 1,44 | Thực tế |
|---|---:|---:|---:|---:|---:|---:|
| Scorecard (champion) | 97.1% | 1.79% | 14.55% | +0.079 | +0.072 | +0.081 |
| LightGBM (challenger) | 97.6% | 1.69% | 21.48% | +0.076 | +0.067 | +0.083 |

Lợi nhuận thực tế cao hơn hay thấp hơn kỳ vọng chủ yếu do tỷ lệ vỡ nợ OOT, không phải do mô hình.

## 5. Thang hạng (PD sản xuất, mốc đã khoá) — chỉ báo cáo

**Scorecard (champion)** — 8/8 hạng có PD ngoài CI Jeffreys

| Hạng | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI) |
|---:|---:|---:|---:|---:|
| 1 | 12.6% | 34 | 0.34% | 0.15% (0.10%–0.20%) |
| 2 | 17.8% | 101 | 0.69% | 0.31% (0.25%–0.37%) |
| 3 | 19.1% | 237 | 1.17% | 0.68% (0.59%–0.76%) |
| 4 | 17.3% | 403 | 1.95% | 1.27% (1.15%–1.39%) |
| 5 | 13.1% | 602 | 3.16% | 2.51% (2.32%–2.71%) |
| 6 | 10.6% | 887 | 5.25% | 4.57% (4.28%–4.87%) |
| 7 | 5.8% | 765 | 9.01% | 7.22% (6.74%–7.72%) |
| 8 | 3.7% | 928 | 18.71% | 13.79% (12.98%–14.63%) |

**LightGBM (challenger)** — 8/8 hạng có PD ngoài CI Jeffreys

| Hạng | % hồ sơ | Vỡ nợ | PD TB | Bad rate (CI) |
|---:|---:|---:|---:|---:|
| 1 | 24.6% | 42 | 0.28% | 0.09% (0.07%–0.12%) |
| 2 | 16.0% | 83 | 0.69% | 0.28% (0.23%–0.35%) |
| 3 | 14.5% | 176 | 1.17% | 0.66% (0.57%–0.76%) |
| 4 | 13.2% | 286 | 1.95% | 1.18% (1.05%–1.33%) |
| 5 | 10.3% | 384 | 3.17% | 2.04% (1.85%–2.25%) |
| 6 | 9.7% | 690 | 5.30% | 3.90% (3.62%–4.19%) |
| 7 | 6.3% | 781 | 9.10% | 6.76% (6.31%–7.23%) |
| 8 | 5.4% | 1515 | 20.22% | 15.32% (14.62%–16.04%) |

## 6. Theo thời gian — chỉ báo cáo

Metric ổn định Kaggle (17 tuần): scorecard 0.605 · LightGBM 0.696. Hình: `reports/full/figures/09_weekly_gini.png` (vùng xám = tuần 77–79 mất dữ liệu FPD).

| Tháng | Vỡ nợ | Gini scorecard | Gini LightGBM |
|---|---:|---:|---:|
| 2020-06 | 782 | 0.617 | 0.700 |
| 2020-07 | 660 | 0.601 | 0.700 |
| 2020-08 | 994 | 0.642 | 0.720 |
| 2020-09 | 1332 | 0.642 | 0.726 |
| 2020-10 | 189 | 0.640 | 0.738 |

**Độ nhạy theo cửa sổ (chỉ báo cáo)**

| Cửa sổ | Mô hình | n | Vỡ nợ | Gini | O/E | Slope |
|---|---|---:|---:|---:|---:|---:|
| toàn bộ 75–91 | scorecard | 183,378 | 3,957 | 0.629 | 0.74 | 1.05 |
| toàn bộ 75–91 | lgbm | 183,378 | 3,957 | 0.715 | 0.69 | 1.09 |
| bỏ 4 tuần cuối (75–87) | scorecard | 130,767 | 2,765 | 0.626 | 0.75 | 1.05 |
| bỏ 4 tuần cuối (75–87) | lgbm | 130,767 | 2,765 | 0.711 | 0.70 | 1.08 |
| bỏ 8 tuần cuối (75–83) | scorecard | 71,291 | 1,635 | 0.606 | 0.82 | 1.02 |
| bỏ 8 tuần cuối (75–83) | lgbm | 71,291 | 1,635 | 0.697 | 0.75 | 1.06 |
| bỏ tuần 77–79 | scorecard | 161,711 | 3,453 | 0.631 | 0.73 | 1.03 |
| bỏ tuần 77–79 | lgbm | 161,711 | 3,453 | 0.717 | 0.68 | 1.09 |

## 7. Ổn định phân bố (PSI điểm so với train 0–59; CSI 19 biến scorecard)

- PSI Scorecard (champion): **0.045** (xanh)
- PSI LightGBM (challenger): **0.002** (xanh)

CSI cao nhất: `pers1_first_incometype_1044T` 0.213 (vàng); `cba1_max_numberofcontrsvalue_358L` 0.181 (vàng); `days90_310L` 0.116 (vàng); `pers1_mindays_birth_259D` 0.107 (vàng); `numinstpaidearly3d_3546850L` 0.085 (xanh)

## 8. Theo nhóm khách — chỉ báo cáo, không phải tuyên bố công bằng

| Nhóm | Mức | Hồ sơ | Vỡ nợ | Gini scorecard | O/E | Tỷ lệ duyệt | Bad rate nhóm duyệt |
|---|---|---:|---:|---:|---:|---:|---:|
| tuổi | < 25 | 7,895 | 483 | 0.453 | 1.14 | 92.9% | 5.10% |
| tuổi | 25–34 | 35,137 | 1,084 | 0.581 | 0.73 | 94.4% | 2.43% |
| tuổi | 35–44 | 39,536 | 912 | 0.641 | 0.68 | 96.3% | 1.85% |
| tuổi | 45–54 | 31,488 | 557 | 0.652 | 0.62 | 97.3% | 1.47% |
| tuổi | ≥ 55 | 69,322 | 921 | 0.584 | 0.78 | 99.4% | 1.24% |
| giới (chỉ giám sát) | F | 118,721 | 2,088 | 0.634 | 0.63 | 97.2% | 1.42% |
| giới (chỉ giám sát) | M | 64,657 | 1,869 | 0.616 | 0.94 | 96.9% | 2.46% |
| khách | cũ | 156,451 | 3,539 | 0.630 | 0.73 | 96.6% | 1.84% |
| khách | mới | 26,927 | 418 | 0.621 | 0.90 | 99.9% | 1.52% |

Tỷ số tỷ lệ duyệt nhỏ nhất/lớn nhất < 0,80 (chỉ mô tả): không nhóm nào.

Giới tính bị loại khỏi mô hình vì chính sách; ở đây chỉ dùng để giám sát. Chênh lệch giữa nhóm có thể do biến khác thay thế.

## 9. Điều cấm sau khi ghép nhãn (đã tuân thủ)

Không chấm lại OOT; không chỉnh mô hình, ngưỡng, cut-off, mốc hạng; không hiệu chỉnh lại PD trên OOT. Mọi phân tích ngoài kế hoạch được gắn nhãn 'khám phá sau'.

