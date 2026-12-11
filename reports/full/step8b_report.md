# Bước 8b — Chạy 1 lần trên 100% dữ liệu (ước lượng lại, không chọn lại)

Chạy lúc 2026-12-11 12:14. Quy tắc + cam kết: `reports/decision_log.md` #28 (ghi trước khi chạy). Config: `configs/config_full.yaml` (khác bản dev đúng các dòng chú thích '8b').

## 1. Kiểm tra dừng (ghi sẵn ở #28)

- #1 Số hàng: train 0–51 **1,065,921**, 52–59 **153,228**, valid **124,132** (OOT 183,378 hồ sơ — chỉ đếm, không đọc nhãn) ✅
- #2 Tái lập: trên 305,972 hồ sơ của bản dev, 0 cột khác (cột danh mục chỉ so ở chỗ bản dev ≠ OTHER) ✅

| # | Kiểm tra | Giá trị | Ngưỡng | Đạt |
|---:|---|---|---|:---:|
| 3 | hash configs/scorecard_spec.json | e1bd045e8be9 | khớp file khoá bản dev | ✅ |
| 3 | hash configs/benchmark_spec.yaml | 0e9daf79024b | khớp file khoá bản dev | ✅ |
| 3 | hash configs/calibration_spec.yaml | e391399ee9da | khớp file khoá bản dev | ✅ |
| 3 | hash configs/oot_acceptance.yaml | 8c7befda77a2 | khớp file khoá bản dev | ✅ |
| 3 | hash configs/reason_groups.yaml | f5e099e1eb0b | khớp file khoá bản dev | ✅ |
| 3 | hash configs/leakage_rules.yaml | 6e57e51a71b9 | khớp file khoá bản dev | ✅ |
| 3 | hash configs/manual_review.yaml | 3be7ba1001fe | khớp file khoá bản dev | ✅ |
| 4 | 19 biến scorecard còn đủ | 19 | = 19 | ✅ |
| 4 | mọi hệ số âm (cùng dấu bản dev) | 19/19 | 19/19 | ✅ |
| 4 | Spearman điểm scorecard dev vs full (20% valid đã nhìn) | 0.9906 | ≥ 0.95 | ✅ |
| 5 | Gini full − dev, scorecard (paired, 20% valid) | +0.0051 (CI -0.000…+0.010) | trong [-0.02; +0.03] | ✅ |
| 5 | Gini full − dev, lgbm (paired, 20% valid) | +0.0195 (CI +0.009…+0.029) | trong [-0.02; +0.05] | ✅ |
| 6 | LightGBM − scorecard (valid full, CI theo tuần) | +0.0977 (CI +0.075…+0.111) | cận dưới > 0 | ✅ |
| 6 | best_iter LightGBM | 679 | < 5000 | ✅ |
| 7 | slope valid scorecard | 0.958 | trong [0.8; 1.2] | ✅ |
| 7 | slope valid lgbm | 1.0 | trong [0.8; 1.2] | ✅ |
| 8 | mức neo tuần 0–74 | 3.2783% (dev 3.3284%) | ± 0.3 điểm % | ✅ |
| 8 | tỷ lệ duyệt valid | 96.45% (dev 96.70%) | ± 3 điểm % | ✅ |
| 8 | điểm cut-off | 541.5 (dev 541.5) | ± 10 điểm | ✅ |

**Kết luận: MỌI kiểm tra dừng ĐẠT → dùng kết quả bản full.**

## 2. Dev (mẫu 20%) vs full (100%)

| | Scorecard dev | Scorecard full | LightGBM dev | LightGBM full |
|---|---:|---:|---:|---:|
| Hồ sơ train / valid | 244,224 / 24,946 | 1,219,149 / 124,132 | 244,224 / 24,946 | 1,219,149 / 124,132 |
| Gini valid | 0.581 | **0.582** | 0.669 | **0.680** |
| KS valid | 0.447 | 0.444 | 0.517 | 0.523 |
| Metric ổn định Kaggle (valid) | 0.487 | 0.554 | 0.565 | 0.641 |
| Slope valid → cách hiệu chỉnh | 0.97 → intercept | 0.96 → intercept | 1.03 → intercept | 1.00 → intercept |
| Hệ số a (intercept) | +0.013 | +0.014 | -0.001 | -0.004 |
| O/E valid (PD thô) | 1.13 | 1.15 | 1.00 | 0.97 |
| Số cây (best_iter → học lại) | — | — | 227 → 259 | 679 → 777 |
| Hạng có PD ngoài CI Jeffreys (valid) | 3/8 | 5/8 | 2/8 | 2/8 |

O/E tính trên PD thô (trước hiệu chỉnh). Mức neo tuần 0–74 đã chứa nhãn valid nên O/E valid không phải bằng chứng PD đúng.

## 3. Valid: 80% hồ sơ chưa từng nhìn vs 20% đã nhìn 15 lần (cùng mô hình bản full)

| Mô hình | Valid full (CI hồ sơ · CI tuần) | 80% chưa nhìn | 20% đã nhìn |
|---|---:|---:|---:|
| scorecard | 0.582 (0.570–0.593 · tuần 0.555–0.611) | 0.581 (0.565–0.594 · tuần 0.556–0.605) | 0.586 (0.557–0.613 · tuần 0.543–0.644) |
| lgbm | 0.680 (0.668–0.690 · tuần 0.664–0.695) | 0.677 (0.664–0.689 · tuần 0.663–0.691) | 0.689 (0.663–0.712 · tuần 0.658–0.726) |

Số hồ sơ / vỡ nợ: full 124,132 / 4,533; 80% chưa nhìn 99,186 / 3,634; 20% đã nhìn 24,946 / 899.
"Chưa nhìn" không hoàn toàn độc lập: cùng giai đoạn tuần 60–74, và mức neo + slope đã dùng nhãn của chúng. Chỉ Gini (khả năng xếp hạng) trên 80% này là sạch. Đây là kiểm tra nội bộ, không thay OOT.

## 4. Cut-off trên valid full (luật duy nhất: điểm scorecard ≥ điểm cut)

- PD hoà vốn 13.3% (giữ nguyên) ⇔ **điểm ≥ 541.5** (dev 541.5)
- Tỷ lệ duyệt **96.4%** (dev 96.7%); bad rate duyệt 3.13% · từ chối 17.78% (dev 3.20% · 15.43%)
- LightGBM ở cùng tỷ lệ duyệt: PD < 18.4% (dev 17.4%); vùng thẩm định PD 10.1%–21.1%

## 5. Ngưỡng OOT điền sẵn (`reports/full/oot_ref.json`, khoá trước Bước 9)

| Mô hình | ref = Gini valid full | Đạt nếu Gini OOT ≥ | Vàng | Trượt nếu < |
|---|---:|---:|---:|---:|
| scorecard | 0.582 | 0.524 | 0.465–0.524 | 0.465 |
| lgbm | 0.680 | 0.612 | 0.544–0.612 | 0.544 |

## 6. Quy mô: thời gian + đỉnh RAM

| Bước | Thời gian | Đỉnh RAM (GB) |
|---|---:|---:|
| 1_features | 4:54.25 | 3.38 |
| 2_scorecard | 2:55.61 | 1.07 |
| 3_lgbm_train | 10:03.24 | 5.55 |
| 4_lgbm_score | 4:53.27 | 1.26 |
| 5_predict | 0:34.46 | 2.83 |

## 7. Công khai

- `min_child_samples` 200 và `categorical.min_count` 100 là số tuyệt đối: trên 5× dữ liệu, mô hình full ít bị điều chuẩn hơn và giữ nhiều mức danh mục hơn (`category_levels_dev_vs_full.csv`). Giữ như đã viết, không chỉnh.
- Mức neo bây giờ là tỷ lệ vỡ nợ tuần 0–74 trên 100% hồ sơ.
- Pha A trên full chỉ để chẩn đoán: `phase_a_full_diagnostic.csv`.
- Tỷ lệ vỡ nợ OOT tổng (2,07%, mẫu 20%) đã được đọc ở Bước 2 → `oe_raw` trên OOT không nói gì về chất lượng mô hình.

