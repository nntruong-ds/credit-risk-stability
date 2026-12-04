-- Bước 1 — Ingest: mỗi nhóm bảng Kaggle thành một VIEW trong DuckDB.
-- VIEW chỉ lưu câu truy vấn, KHÔNG copy dữ liệu: DuckDB đọc thẳng parquet khi cần.
-- Bảng bị chia nhiều file (…_0, …_1, …) được gộp bằng glob '*'.
-- ${RAW} và ${BASE_FILTER} do src/crs/data/ingest.py thay vào.
--
-- Hậu tố tên bảng = depth:
--   depth 0: 1 dòng / case_id                       (base, static_0, static_cb_0)
--   depth 1: nhiều dòng / case_id, khoá num_group1  (lịch sử: hồ sơ cũ, CIC, thuế…)
--   depth 2: khoá (case_id, num_group1, num_group2) (chi tiết lồng thêm một tầng)

-- Bảng gốc: case_id, date_decision, MONTH, WEEK_NUM, target.
-- Khi dev, BASE_FILTER = "WHERE hash(case_id) % 5 = 0" → 20% hồ sơ, cố định giữa các lần chạy.
CREATE OR REPLACE VIEW base AS
  SELECT * FROM read_parquet('${RAW}/train_base.parquet') ${BASE_FILTER};

-- depth 0
CREATE OR REPLACE VIEW static_0 AS
  SELECT * FROM read_parquet('${RAW}/train_static_0_*.parquet', union_by_name = true);
CREATE OR REPLACE VIEW static_cb_0 AS
  SELECT * FROM read_parquet('${RAW}/train_static_cb_0.parquet');

-- depth 1
CREATE OR REPLACE VIEW applprev_1 AS
  SELECT * FROM read_parquet('${RAW}/train_applprev_1_*.parquet', union_by_name = true);
CREATE OR REPLACE VIEW person_1 AS
  SELECT * FROM read_parquet('${RAW}/train_person_1.parquet');
CREATE OR REPLACE VIEW credit_bureau_a_1 AS
  SELECT * FROM read_parquet('${RAW}/train_credit_bureau_a_1_*.parquet', union_by_name = true);
CREATE OR REPLACE VIEW credit_bureau_b_1 AS
  SELECT * FROM read_parquet('${RAW}/train_credit_bureau_b_1.parquet');
CREATE OR REPLACE VIEW tax_registry_a_1 AS
  SELECT * FROM read_parquet('${RAW}/train_tax_registry_a_1.parquet');
CREATE OR REPLACE VIEW tax_registry_b_1 AS
  SELECT * FROM read_parquet('${RAW}/train_tax_registry_b_1.parquet');
CREATE OR REPLACE VIEW tax_registry_c_1 AS
  SELECT * FROM read_parquet('${RAW}/train_tax_registry_c_1.parquet');
CREATE OR REPLACE VIEW deposit_1 AS
  SELECT * FROM read_parquet('${RAW}/train_deposit_1.parquet');
CREATE OR REPLACE VIEW debitcard_1 AS
  SELECT * FROM read_parquet('${RAW}/train_debitcard_1.parquet');
CREATE OR REPLACE VIEW other_1 AS
  SELECT * FROM read_parquet('${RAW}/train_other_1.parquet');

-- depth 2 (Bước 3 chỉ dùng nếu dư thời gian)
CREATE OR REPLACE VIEW applprev_2 AS
  SELECT * FROM read_parquet('${RAW}/train_applprev_2.parquet');
CREATE OR REPLACE VIEW person_2 AS
  SELECT * FROM read_parquet('${RAW}/train_person_2.parquet');
CREATE OR REPLACE VIEW credit_bureau_a_2 AS
  SELECT * FROM read_parquet('${RAW}/train_credit_bureau_a_2_*.parquet', union_by_name = true);
CREATE OR REPLACE VIEW credit_bureau_b_2 AS
  SELECT * FROM read_parquet('${RAW}/train_credit_bureau_b_2.parquet');
