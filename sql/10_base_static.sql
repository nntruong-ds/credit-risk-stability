-- Bước 3a — depth 0: base + static_0 + static_cb_0 → 1 dòng / case_id.
-- Chạy sau 00_views.sql. Tạo TEMP VIEW d0 (chưa đổi kiểu danh mục — việc đó ở categorical.py).
--
-- Quy tắc:
--   1. LEFT JOIN từ base: giữ mọi hồ sơ, kể cả 26 nghìn hồ sơ không có static_cb_0 (Bước 1).
--   2. Cột ngày (*D, dạng chữ) → số ngày TRƯỚC date_decision: days_<tên cột>.
--      Âm = sự kiện SAU ngày quyết định → nghi rò rỉ, Bước 5 kiểm tra. Không giữ ngày tuyệt đối.
--   3. MONTH không được lấy vào. WEEK_NUM, date_decision, target chỉ là cột meta (để chia tập, không làm feature).
--   4. Dữ liệu thuế đổi phiên bản (EDA ý 6): gộp phiên bản 1 + 2 bằng COALESCE (đã kiểm tra cùng
--      định nghĩa và cùng phân phối ở tuần 34–40). Phiên bản 3 (mã 49xxxxx) có thang đo khác,
--      không gộp, để nguyên cho Bước 5 xem xét.
--   5. birthdate_574D trùng thông tin dateofbirth_337D → bỏ.

CREATE OR REPLACE TEMP VIEW d0 AS
WITH cb AS (
    SELECT * EXCLUDE (responsedate_1012D, responsedate_4527233D,
                      pmtcount_693L, pmtcount_4527229L,
                      pmtaverage_3A, pmtaverage_4527227A,
                      assignmentdate_238D, assignmentdate_4527235D,
                      birthdate_574D),
           coalesce(responsedate_4527233D, responsedate_1012D)     AS taxv12_responsedate_D,
           coalesce(pmtcount_4527229L, pmtcount_693L)              AS taxv12_pmtcount_L,
           coalesce(pmtaverage_4527227A, pmtaverage_3A)            AS taxv12_pmtaverage_A,
           coalesce(assignmentdate_4527235D, assignmentdate_238D)  AS taxv12_assignmentdate_D
    FROM static_cb_0
),
joined AS (
    SELECT b.case_id,
           b.WEEK_NUM,
           b.target,
           CAST(b.date_decision AS DATE)        AS date_decision,
           CAST(cb.case_id IS NOT NULL AS INT)  AS has_cb,
           s0.* EXCLUDE (case_id),
           cb.* EXCLUDE (case_id)
    FROM base b
    LEFT JOIN static_0 s0 ON s0.case_id = b.case_id
    LEFT JOIN cb          ON cb.case_id = b.case_id
)
SELECT COLUMNS(c -> NOT (c LIKE '%D') OR c = 'date_decision'),
       date_decision - TRY_CAST(COLUMNS(c -> c LIKE '%D' AND c <> 'date_decision') AS DATE) AS 'days_\0'
FROM joined;
