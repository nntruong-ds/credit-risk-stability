# Nhật ký đọc tập valid (tuần 60–74)

Valid chỉ có **899 ca vỡ nợ** (mẫu 20%). Mỗi lần dùng valid để **chọn** một thứ gì đó, con số valid sau đó lạc quan hơn một chút.
Nhật ký này ghi **mọi** lần đọc nhãn valid, để người thẩm định đếm được valid đã "gánh" bao nhiêu quyết định.
OOT (tuần 75–91): **chưa mô hình nào được chấm trên OOT**. Khoá bằng `OOTLockedError` trong `split.load()` (là quy ước trong code: `features.parquet` vẫn chứa nhãn OOT).

**Đính chính 10/12 (rà soát PHẦN R):** nhãn OOT đã được đọc **một lần ở mức tổng** ở Bước 2/4, trước khi khoá: số hồ sơ 36.802, số vỡ nợ 760, tỷ lệ 2,07% (`eda_notes.md`, `split_summary.md`), cùng tỷ lệ missing của X theo tuần. Con số 2,07% sau đó được nhắc trong hai file đã khoá: `oot_acceptance.yaml` (dòng `oe_raw`) và `calibration_spec.yaml`. Bản ghi cũ "OOT chưa đọc lần nào" là không chính xác.

| # | Ngày | Bước | Đọc để làm gì | Có dùng để CHỌN không? | Ghi chú |
|---|---|---|---|---|---|
| 1 | 07/12 | 4 | Smoke test LightGBM mặc định (648 biến): Gini 0,638 | Không (chỉ kiểm tra pipeline) | |
| 2 | 07/12 | 4 | Random vs time split: O/E 1,02 vs 0,86 | Có — chọn chia theo thời gian | Quyết định này đúng cả khi không nhìn valid (bản chất bài toán) |
| 3 | 07/12 | 4 | Bỏ 9 biến địa lý: Gini 0,672 (1 lần chạy) | Không — quyết định cuối làm lại ở B3 Bước 5 **trong train** (tuần 45–59) | |
| 4 | 08/12 | 5 | Smoke sau audit (B4): Gini 0,668 | Không (chỉ báo cáo; quy tắc không sửa theo con số này) | Chạy lại 4 lần khi soi tay; quyết định soi tay chỉ dựa trên X (AV, giá trị mặc định) |
| 5 | 08/12 | 5 | Thêm: số hồ sơ không có bureau A trong valid (827, 25 ca vỡ nợ) | Có — bác đề xuất đánh giá riêng phân khúc này (quá ít ca) | |
| 6 | 08/12 | 5b | Smoke sau khi bỏ 3 biến giới tính: Gini valid 0,652 (CI 0,624–0,677), trước đó 0,668 | Không — quyết định bỏ giới tính là chính sách, đã chốt trước; chi phí đo trong train (B5: −0,002, CI −0,008…+0,004) | Chênh 0,016 trên valid nằm trong sai số (1 lần chạy, CI chồng nhau) |
| 7 | 08/12 | 6 | Scorecard: đọc valid **1 lần** sau khi khoá spec (sha256 lúc 17:01:52): Gini 0,585 (CI 0,556–0,614), O/E 0,91, kiểm đảo chiều WoE | Không — 0 biến đảo chiều nên không bỏ biến nào | Quy tắc đảo chiều viết trong spec trước khi đọc |
| 8 | 08/12 | 6 | Chạy lại scorecard (mô hình tất định, kỳ vọng y hệt lần #7) để cập nhật cách tính lý do từ chối | Không — chọn mốc "trung bình" dựa trên **X của train**; phát hiện vấn đề nhờ phân bố lý do trên valid (X, không nhãn) | Mốc "max" làm 84% hồ sơ valid có cùng 2 lý do số 1 |
| 9 | 08/12 | 6 | Chạy lại audit + scorecard sau khi loại biến đổi bảng mã (#19) và thêm điều kiện PSI vào lọc ổn định | **Có (gián tiếp)** — vấn đề được phát hiện nhờ phân bố X valid; quyết định loại dựa trên bằng chứng trong train | Gini valid sau lần chạy này lạc quan hơn một chút; con số chính thức là OOT (Bước 9) |
| 10 | 09/12 | 7 | Chấm 5 dòng benchmark (scorecard, LightGBM, XGBoost, CatBoost, LightGBM-19 biến) **1 lần**, sau khi khoá spec + tiêu chí OOT + mô hình (sha256 lúc 04:03:34) | **Có** — chọn challenger theo quy tắc khoá trước: LightGBM (0,673; max 3 GBM 0,673) | Bảng decile + bảng chéo quintile chỉ mô tả, chưa có cut-off |
| 11 | 09/12 | 7 | Đồng thuận lý do từ chối scorecard vs LightGBM trên 20% hồ sơ valid điểm tệ nhất | Không — chỉ dùng X | 66% (CI 65–67%) so với 40% nếu ngẫu nhiên |
| 12 | 10/12 | 8 | Chấm PD thô scorecard + LightGBM cho tuần 0–74 **1 lần** → `data/interim/preds_0_74.parquet` (spec khoá 15:04:18). Từ file này: slope (hình dạng), thang hạng, cut-off | **Có** — đo slope để chọn cách hiệu chỉnh (cả 2 ra "chỉ intercept"); tỷ lệ duyệt valid 96,5% là đầu ra của PD hoà vốn, không chọn | Mức PD neo vào tuần 0–74 (3,33%), không neo valid. Pha calibrate chạy lại 1 lần (lỗi code) chỉ đọc parquet, không đọc thêm valid |
| 13 | 10/12 | 8a (v2) | Scorecard học lại trên dữ liệu point-in-time với **spec v1 giữ nguyên** (hash khớp), đọc valid 1 lần: Gini 0,581 (CI 0,552–0,609), O/E 1,13, kiểm đảo chiều WoE | Không — 0 biến đảo chiều; không chọn lại biến | Cam kết dùng v2 ghi trước (decision log #26). Pha B v2 chạy `--no-valid` (không có B4) |
| 14 | 10/12 | 8a (v2) | Chấm scorecard v2 + LightGBM v2 (300 biến) + LightGBM-19 biến **1 lần** sau khi khoá (sha256 lúc 18:02:48): LightGBM 0,669 (v1 0,673), chênh vs scorecard +0,088 (CI theo tuần +0,061…+0,106) | Không — challenger giữ LightGBM theo #22 (`challenger_fixed`), XGBoost/CatBoost không học lại | Thêm metric ổn định Kaggle + CI theo tuần vào bảng |
| 15 | 10/12 | 8a (v2) | Chấm PD thô v2 cho tuần 0–74 **1 lần** → `preds_0_74.parquet` (spec Bước 8 khoá 18:03:56). Từ file này: slope, thang hạng, cut-off | Có (như #12) — slope 0,97 / 1,03 → cả hai "chỉ intercept" theo luật cũ; cut-off là đầu ra của PD hoà vốn | Bản v1 của file: `data/interim/v1/`. Pha calibrate chạy lại 1 lần (sửa trình bày báo cáo), chỉ đọc parquet |
