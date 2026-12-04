# Mỗi target = một bước trong kế hoạch. Target mới được thêm khi làm tới bước đó.
PY   := .venv/bin/python
COMP := home-credit-credit-risk-model-stability
RAW  := data/raw

.PHONY: setup download data test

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

test:
	$(PY) -m pytest -q
