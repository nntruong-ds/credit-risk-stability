# credit-risk-stability

Mô hình rủi ro tín dụng (PD) **ổn định theo thời gian** trên dữ liệu Kaggle
[Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability) (2024).

> **Kết quả OOT (đọc 1 lần, tuần 75–91, 183.378 hồ sơ; tiêu chí khoá trước):** scorecard Gini 0,629 · LightGBM 0,715 → cả hai **ĐẠT**; LightGBM qua đủ 4 điều kiện đổi champion (chênh +0,086, CI theo tuần +0,079…+0,094) → khuyến nghị đổi. PD đánh giá cao hơn thực tế (O/E 0,74) — phù hợp nhãn chưa chín, không hiệu chỉnh trên OOT. Chi tiết: `reports/full/oot_report.md`.
>
> Đang làm tiếp: model card.

## Nguyên tắc

- Chia train / valid / OOT **theo tuần** (`WEEK_NUM`), không dùng random split.
- Mọi quyết định (chọn biến, tham số, calibration, cut-off) chỉ dựa trên train + valid. OOT chỉ để đo, chạy đúng một lần.
- Champion: scorecard (WoE + logistic). Challenger: LightGBM.

## Chạy lại

```bash
make setup      # tạo .venv, cài đúng phiên bản trong requirements.txt
make download   # cần ~/.kaggle/kaggle.json và đã Join cuộc thi trên Kaggle
make data       # Bước 1: VIEW DuckDB + reports/table_summary.md
make features   # Bước 3: data/processed/features.parquet, 1 dòng / case_id
make smoke      # Bước 4: chia train/valid/OOT theo tuần + smoke test LightGBM
make audit      # Bước 5: leakage audit 2 pha (Pha A chốt quy tắc trước khi nhìn nhãn) → reports/feature_audit.csv
make scorecard  # Bước 6: scorecard champion WoE + logistic → reports/scorecard_report.md, scorecard_table.csv
make benchmark-train  # Bước 7 pha 1: học LightGBM/XGBoost/CatBoost (chỉ train) + khoá sha256 (~30 phút)
make benchmark  # Bước 7 pha 2: kiểm hash, đọc valid 1 lần, chọn challenger → reports/benchmark_report.md
make step8      # Bước 8: khoá spec → chấm PD tuần 0–74 (valid 1 lần) → hiệu chỉnh, thang 8 hạng, cut-off → reports/calibration_report.md
make test
```

Dữ liệu Kaggle không nằm trong repo (`data/` bị `.gitignore`).

## Tiến độ

- [x] Bước 0 — Môi trường
- [x] Bước 1 — Ingest bằng DuckDB
- [x] Bước 2 — EDA theo thời gian
- [x] Bước 3 — SQL feature engineering (depth 0 + 1; depth 2 chưa làm)
- [x] Bước 4 — Chia theo thời gian (OOT khoá) + smoke test
- [x] Bước 5 — Leakage audit (649 → 300 feature ở bản v2; quy tắc chốt trước khi nhìn nhãn, sha256 trong `reports/audit_freeze.txt`)
- [x] Bước 6 — Scorecard (19 biến, spec khoá trước khi đọc valid; Gini valid 0,581, CI 0,552–0,609)
- [x] Bước 7 — LightGBM challenger + so sánh 4 mô hình (valid v2: LightGBM 0,669 vs scorecard 0,581, chênh +0,088, CI theo tuần +0,061…+0,106; tiêu chí OOT khoá trước)
- [x] Bước 8 — Calibration + cut-off theo lợi nhuận (neo mức 0–74 = 3,33%, chỉ dịch intercept; PD hoà vốn 13,3% ⇔ điểm ≥ 541,5; thang 8 hạng)
- [x] Bước 8a — Rà soát trước OOT → **bản v2**: lọc point-in-time mọi bảng depth 1, bỏ 11 cột mô tả sự kiện sau quyết định, chạy lại Bước 5–8 không chọn lại gì (`make v2`; so sánh v1/v2 trong `reports/decision_log.md` #26–27, bản v1 ở `reports/v1/`)
- [x] Bước 8b — Chạy 1 lần trên 100% dữ liệu (1,53 triệu hồ sơ; `make full`): ước lượng lại, không chọn lại; 8/8 kiểm tra dừng đạt. Valid full: scorecard 0,582 · LightGBM 0,680; trên 80% valid chưa từng nhìn: 0,581 · 0,677. Ngưỡng OOT điền sẵn và khoá (`reports/full/step8b_report.md`, `oot_ref.json`)
- [x] Bước 9 — Kiểm định OOT 1 lần (`make oot-freeze && make oot`): scorecard 0,629 · LightGBM 0,715, cả hai ĐẠT; đủ C1–C4 → khuyến nghị đổi sang LightGBM. Gini OOT cao hơn valid → phân tích ngoài kế hoạch ở `reports/full/oot_posthoc.md` (decision log #32)
- [x] Bước 10 — Giám sát 2 lớp (`make monitor-freeze && make monitor`): ngưỡng khoá từ train (tuần 1–59), chạy lại tuần 60–91. PSI điểm xanh suốt nhưng 16 biến báo đỏ vì thiếu dữ liệu (tái hiện sự cố FPD tuần 76–82 đã biết từ EDA; cột việc làm, paytype) → PSI điểm một mình không đủ. O/E chỉ tạm tính (không biết độ chín nhãn). `reports/full/monitoring_report.md`, decision log #33–34
- [x] Bước 11 — API chấm điểm **demo** (`make serve`, `make api-parity`): FastAPI trên feature đã tổng hợp; trả **khuyến nghị** approve/decline theo đúng luật đã khoá, cờ vùng thẩm định, lý do nội bộ và lý do cho khách (bỏ nhóm nhân khẩu), cờ chất lượng dữ liệu; LightGBM chạy bóng (chỉ ghi log); từ chối khởi động nếu mô hình khác bản đã kiểm định. Trên 20.000 hồ sơ valid đi qua JSON + HTTP: điểm, khuyến nghị, hạng trùng tuyệt đối với batch (`reports/full/api_parity.md`). Không phải hệ thống production: không có pipeline dữ liệu thô → feature, không xác thực, không cam kết hiệu năng
- [ ] Bước 12 — Model card
