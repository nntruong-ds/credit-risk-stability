# Mỗi target = một bước trong kế hoạch. Target mới được thêm khi làm tới bước đó.
# máy khác / CI: make test PY=python
PY   ?= .venv/bin/python
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
COMP := home-credit-credit-risk-model-stability
RAW  := data/raw

.PHONY: setup download data features split smoke audit-a audit scorecard benchmark-train benchmark step8 v2 full oot-freeze oot oot-posthoc monitor-freeze monitor serve api-freeze api-parity explain business test

## Bước 0: tạo môi trường đúng phiên bản đã pin
setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -e .

## Bước 0: tải dữ liệu (cần ~/.kaggle/kaggle.json và đã bấm Join cuộc thi trên Kaggle)
## Chỉ giải nén parquet của tập train + feature_definitions.csv (bỏ csv_files cho đỡ tốn đĩa)
download:
	.venv/bin/kaggle competitions download -c $(COMP) -p $(RAW)
	unzip -q -o $(RAW)/$(COMP).zip 'parquet_files/train/*' 'feature_definitions.csv' -d $(RAW)
	ls $(RAW)/parquet_files/train | wc -l

## Bước 1: tạo VIEW DuckDB + bảng tóm tắt reports/table_summary.md
data:
	$(PY) -m crs.data.ingest

## Bước 3: gộp bảng → data/processed/features.parquet (1 dòng / case_id)
features:
	$(PY) -m crs.features.build

## Bước 4: chia train/valid/OOT theo tuần → splits.parquet + reports/split_summary.md
split:
	$(PY) -m crs.split

## Bước 4: smoke test LightGBM mặc định → reports/smoke_report.md (chỉ để bắt lỗi pipeline)
smoke: split
	$(PY) -m crs.smoke

## Bước 5 — Pha A: quy tắc leakage KHÔNG dùng nhãn → reports/audit_phase_a.csv + audit_freeze.txt (hash)
audit-a:
	$(PY) -m crs.audit.rules

## Bước 5 — Pha B: AUC đơn biến, adversarial, ablation địa lý, smoke sau audit → reports/leakage_report.md
audit: audit-a
	$(PY) -m crs.audit.leakage

## Bước 6: scorecard champion (WoE + logistic) → reports/scorecard_report.md, scorecard_table.csv
scorecard:
	$(PY) -m crs.models.scorecard

## Bước 7 — pha 1: học 4 mô hình (CHỈ train), rồi khoá spec + tiêu chí OOT + mô hình (sha256). ~30 phút (CatBoost chậm)
benchmark-train:
	$(PY) -m crs.models.benchmark train

## Bước 7 — pha 2: kiểm hash rồi đọc valid ĐÚNG 1 LẦN → reports/benchmark_report.md, models/challenger.json
benchmark:
	$(PY) -m crs.models.benchmark score

## Bước 8: khoá spec → chấm PD tuần 0–74 (đọc valid 1 lần) → hiệu chỉnh + thang hạng + cut-off → reports/calibration_report.md
step8:
	$(PY) -m crs.models.calibrate freeze
	$(PY) -m crs.models.calibrate predict
	$(PY) -m crs.models.calibrate calibrate

## Bản v2 (rà soát PHẦN R, decision log #26): lọc point-in-time mọi bảng depth 1 + quy tắc R3b, rồi chạy lại
## Bước 5–8 KHÔNG chọn lại gì (spec scorecard, tham số LightGBM, luật hiệu chỉnh giữ nguyên). Đọc valid 3 lần (#13–#15).
v2: features audit-a
	$(PY) -m crs.audit.leakage --no-valid
	$(PY) -m crs.models.scorecard refit
	$(PY) -m crs.models.benchmark train
	$(PY) -m crs.models.benchmark score
	$(PY) -m crs.models.calibrate freeze
	$(PY) -m crs.models.calibrate predict
	$(PY) -m crs.models.calibrate calibrate

## Bước 8b: chạy 1 lần trên 100% dữ liệu (decision log #28) — ~1–1,5 giờ, cần ~5 GB RAM trống.
## Mỗi dòng ghi thời gian + đỉnh RAM vào data/interim/full/logs/. Có kiểm tra dừng → hỏng thì dừng, KHÔNG mở OOT.
FULL := CRS_CONFIG=configs/config_full.yaml
TIME := /usr/bin/time -v
LOG  := data/interim/full/logs
full:
	$(FULL) $(PY) -m crs.fullrun seed
	$(FULL) $(TIME) $(PY) -m crs.features.build 2>&1 | tee $(LOG)/1_features.log
	$(FULL) $(PY) -m crs.fullrun check-data
	$(FULL) $(PY) -m crs.fullrun phase-a
	$(FULL) $(TIME) $(PY) -m crs.models.scorecard refit 2>&1 | tee $(LOG)/2_scorecard.log
	$(FULL) $(TIME) $(PY) -m crs.models.benchmark train 2>&1 | tee $(LOG)/3_lgbm_train.log
	$(FULL) $(TIME) $(PY) -m crs.models.benchmark score 2>&1 | tee $(LOG)/4_lgbm_score.log
	$(FULL) $(PY) -m crs.models.calibrate freeze
	$(FULL) $(TIME) $(PY) -m crs.models.calibrate predict 2>&1 | tee $(LOG)/5_predict.log
	$(FULL) $(PY) -m crs.models.calibrate calibrate
	$(FULL) $(PY) -m crs.fullrun report

## Bước 9: LẦN ĐỌC OOT DUY NHẤT (decision log #31, configs/oot_analysis_plan.yaml). Phải commit code + kế hoạch TRƯỚC.
## oot-freeze: khoá (cần git sạch) + parity (chấm lại valid phải trùng 8b). oot: S1 chấm không nhãn → S2 ghép nhãn 1 lần → đánh giá.
oot-freeze:
	$(FULL) $(PY) -m crs.oot freeze
	$(FULL) $(PY) -m crs.oot parity
oot:
	$(FULL) $(TIME) $(PY) -m crs.oot score 2>&1 | tee $(LOG)/6_oot_score.log
	$(FULL) $(PY) -m crs.oot join
	$(FULL) $(PY) -m crs.oot evaluate
## Chạy lại phần đánh giá (chỉ đọc parquet; sửa lỗi code phân tích) — mỗi lần ghi hash vào reports/full/oot_freeze.txt
oot-evaluate:
	$(FULL) $(PY) -m crs.oot evaluate
## Khám phá sau (ngoài kế hoạch, không đổi kết luận): vì sao Gini OOT cao hơn valid
oot-posthoc:
	$(FULL) $(PY) -m crs.oot_posthoc

## Bước 10: giám sát — khoá tham chiếu từ train, rồi chạy lại tuần 60–91
monitor-freeze:
	$(FULL) $(PY) -m crs.monitoring.run freeze
monitor:
	$(FULL) $(PY) -m crs.monitoring.run replay

## Bước 11: API chấm điểm (demo) — mở http://127.0.0.1:8000/docs ; kiểm API khớp mô hình đã kiểm định
serve:
	$(FULL) $(PY) -m uvicorn crs.serving.app:app --port 8000
api-freeze:
	$(FULL) $(PY) -c "from crs.serving.bundle import freeze_reference; from crs.oot import _cfg; freeze_reference(_cfg())"
api-parity:
	$(FULL) $(PY) -W ignore -m crs.serving.parity

## Rà soát PHẦN S: giải thích LightGBM bằng TreeSHAP (chỉ valid)
explain:
	$(FULL) $(PY) -m crs.explain

## Rà soát PHẦN S: ví dụ minh hoạ bằng VND (chỉ valid, mọi số là giả định)
business:
	$(FULL) $(PY) -m crs.business.illustrate

test:
	$(PY) -m pytest -q
