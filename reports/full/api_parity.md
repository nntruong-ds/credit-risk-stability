# Bước 11 — API khớp mô hình đã kiểm định? ĐẠT

20,000 hồ sơ valid (tuần 60–74, seed 42) đọc thô từ `features.parquet` → JSON → HTTP `/score/batch` (lô 1000) → so với `preds_0_74.parquet` (Bước 8b). Ngưỡng: khác = 0, lệch ≤ 1e-09.

| Kiểm tra | Kết quả |
|---|---:|
| điểm scorecard khác (số hồ sơ) | 0 |
| khuyến nghị khác | 0 |
| hạng khác | 0 |
| PD scorecard lệch lớn nhất | 0 |
| PD thô LightGBM lệch lớn nhất (trong tiến trình) | 0 |

Tốc độ (TestClient, 1 tiến trình): 1,633 hồ sơ/giây theo lô 1000 (12.2 giây).
Độ trễ 1 yêu cầu (500 lần, TestClient, không qua mạng): p50 48 ms · p95 143 ms · p99 152 ms.
Khuyến nghị: duyệt 96.6%, vùng thẩm định 4.9%; danh mục lạ → OTHER: 0 hồ sơ.

Lúc 2026-12-11 17:34:14; git 3863edc; mô hình: `scorecard.pkl` d4beadfb0ae3, `lgbm_0_59.txt` 8c20469d2a6a, `benchmark_meta.json` bee6c04f089c, `calibration.json` 49b18c35bf6f, `categorical_map.json` 155715f8ee17, `feature_audit.csv` 97af1e31dd39
