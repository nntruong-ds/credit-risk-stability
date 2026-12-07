# Decision log

Mỗi quyết định quan trọng của dự án: **phát hiện → bằng chứng → quyết định → tác động**.
Số liệu trên mẫu dev 20% (305.972 hồ sơ) trừ khi ghi khác. Cập nhật dần qua từng bước; bản cuối đưa lên đầu README (Bước 12).

| # | Bước | Phát hiện | Bằng chứng | Quyết định | Tác động / trạng thái |
|---|---|---|---|---|---|
| 1 | 2, 4 | Tỷ lệ vỡ nợ trôi qua 3 giai đoạn | 2,78% → 4,00% → 2,20% (tuần 0–35 / 36–63 / 64–91); số hồ sơ đi cùng chiều | Chia train/valid/OOT **theo tuần**; OOT khoá tới Bước 9 | Random split không thổi phồng Gini (0,62–0,63 vs 0,638, CI chồng nhau) nhưng **che độ lệch xác suất**: O/E ≈ 1,02 (random) vs **0,86** (theo thời gian) |
| 2 | 2, 3 | Dữ liệu thuế đổi phiên bản 2 lần | v1 ≈ v2 ở đoạn chồng lấn (TB 5,77 vs 5,90); v3 gấp đôi, không chồng lấn | `COALESCE` v1 + v2; giữ riêng v3 | Không trộn hai đại lượng khác thang đo |
| 3 | 1, 3 | 26.183 hồ sơ (bản full) không có `static_cb_0` | `static_cb_0` 1.500.476 dòng < base 1.526.659 | `LEFT JOIN` + cờ `has_cb` | Không mất hồ sơ (test `test_left_join_keeps_cases_without_cb`) |
| 4 | 3 | Gộp depth 1 vượt RAM 15 GB | Hết RAM 2 lần ở giới hạn 6 GB | Gộp từng bảng, chia 16 lô theo `case_id`, parquet trung gian | Đỉnh RAM 4,7 GB, 56 giây trên mẫu |
| 5 | 3 | 68/83 cột số ngày có giá trị âm (sự kiện sau ngày quyết định) | vd `refreshdate` âm ở 277.967 hồ sơ; `dateofcredend` là ngày đáo hạn kế hoạch | **Chờ Bước 5**: phân loại ngày kế hoạch / ngày cập nhật, kiểm tra AUC đơn biến | — |
| 6 | 4 | 9 cột quận/mã bưu chính (150–280 nhóm) đứng đầu importance | LightGBM mặc định: khoảng cách Gini train–valid 0,26; bỏ 9 cột → 0,15, Gini valid không giảm (0,672, 1 lần chạy) | **Chờ Bước 5**: ablation bỏ / frequency encoding; scorecard không dùng địa lý | Xác nhận cuối ở OOT với paired bootstrap CI |
| 7 | 2 | Nhóm cột FPD trống 100% tuần 77–79 | heatmap missing (Hình 3) | Giữ cột; giám sát missing ở Bước 10 | Ví dụ thật cho "lỗi dữ liệu → sửa pipeline trước khi đụng mô hình" |
| 8 | 3 | `credit_bureau_a_2` 188 triệu dòng (depth 2) | `table_summary.md` | Bỏ depth 2 | Ghi vào Hạn chế |
| 9 | A2 | Mã `a55475b1` là giá trị phổ biến nhất ở 41/48 cột danh mục | đếm giá trị trên `static_0`, `static_cb_0`, `applprev_1`, `person_1`, `credit_bureau_a/b_1` | **Chờ Bước 5–6**: suy luận là mã "trống/không xác định", cân nhắc gộp với missing | — |
| 10 | A2 | 2,15% hồ sơ vay cũ (`applprev_1`) được tạo **sau** ngày quyết định | `creationdate_885D > date_decision`; ví dụ `case_id` 1373368 có 3/10 hồ sơ như vậy | **Chờ Bước 5**: lọc `creationdate_885D` ≤ ngày quyết định trước khi gộp | `prev1_n_rows` hiện đếm cả hồ sơ tương lai |
