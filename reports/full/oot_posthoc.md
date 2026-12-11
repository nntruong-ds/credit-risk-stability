# Bước 9 — KHÁM PHÁ SAU: vì sao Gini OOT cao hơn valid?

> Không có trong kế hoạch đã khoá → **không đổi kết luận** của `oot_report.md`. Chỉ đọc parquet đã có.

## Gini theo cửa sổ (CI bootstrap theo hồ sơ, 500 lần)

| Cửa sổ | Mô hình | Hồ sơ | Vỡ nợ | Bad rate | Gini (CI) |
|---|---|---:|---:|---:|---:|
| valid 60–64 (bad rate cao) | scorecard | 73,201 | 3,342 | 4.57% | 0.547 (0.530–0.562) |
| valid 60–64 (bad rate cao) | lgbm | 73,201 | 3,342 | 4.57% | 0.664 (0.650–0.677) |
| valid 65–74 | scorecard | 50,931 | 1,191 | 2.34% | 0.624 (0.601–0.646) |
| valid 65–74 | lgbm | 50,931 | 1,191 | 2.34% | 0.681 (0.659–0.704) |
| OOT 75–91 | scorecard | 183,378 | 3,957 | 2.16% | 0.629 (0.617–0.642) |
| OOT 75–91 | lgbm | 183,378 | 3,957 | 2.16% | 0.715 (0.705–0.725) |

Tương quan bad rate tuần ↔ Gini tuần (valid + OOT, tuần ≥ 30 ca vỡ nợ, 31 tuần): scorecard -0.53 · lgbm -0.30

## Đọc thế nào

- Scorecard: Gini valid bị kéo xuống bởi tuần 60–64 (bad rate ~4–5%); từ tuần 65 (bad rate ~2%) đã ngang OOT → gần hết chênh valid–OOT nằm ở tuần 60–64.
- LightGBM: KHÔNG giải thích được như vậy — valid 65–74 ≈ valid tổng (~0,68), OOT vẫn cao hơn ~0,03 (CI chồng nhau một phần). Phần chênh này để ngỏ.
- Tuần có bad rate thấp thường có Gini cao hơn. Phù hợp với giả thuyết **nhãn chưa chín**: hồ sơ gần đây mới kịp vỡ nợ những ca vỡ sớm, mà ca vỡ sớm thường dễ xếp hạng hơn. O/E nửa sau thấp hơn nửa đầu (mục 3 báo cáo chính) cùng chiều.
- **Không tách được** khỏi thay đổi thật của tập khách hàng hoặc chính sách duyệt. Gini OOT cao chưa phải bằng chứng mô hình tốt hơn trong tương lai; cần theo dõi khi nhãn chín (Bước 10).
