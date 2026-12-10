# Mỗi target = một bước trong kế hoạch. Target mới được thêm khi làm tới bước đó.
PY   := .venv/bin/python
COMP := home-credit-credit-risk-model-stability
RAW  := data/raw

.PHONY: setup download data features split smoke audit-a audit scorecard benchmark-train benchmark step8 v2 test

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

test:
	$(PY) -m pytest -q
