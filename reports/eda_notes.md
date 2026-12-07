# Nhận xét EDA (Bước 2)

Dữ liệu: mẫu dev 20% (`hash(case_id) % 5 = 0`), 305.972 hồ sơ, tuần 0–91 (01/01/2019 → 05/10/2020).
Notebook: `notebooks/01_eda.ipynb`. Hình: `reports/figures/01–05`.
Mọi nguyên nhân ghi "giả thuyết" là suy luận từ thời điểm trùng khớp. Dữ liệu không đủ để chứng minh.

## 1. Số hồ sơ theo tuần — 3 giai đoạn, tập valid rất nhỏ (Hình 1)

- Ổn định ~3.300 hồ sơ/tuần (tuần 0–21) → tăng lên ~4.500 từ tuần 22 (06/2019), đỉnh tuần 51 (7.211 hồ sơ, 24–30/12/2019) → sụt mạnh từ tuần 64, đáy tuần 68 (21–27/04/2020, 164 hồ sơ), hồi dần từ tuần 71.
- Giả thuyết: đỉnh cuối 2019 là mùa mua sắm cuối năm; cú sụt tuần 65–70 trùng giai đoạn phong toả COVID-19.
- Hệ quả: valid (tuần 60–74) chỉ có 24.946 hồ sơ, 899 ca vỡ nợ (~1/10 train). Riêng tuần 65–70 có 2.883 hồ sơ, 70 ca vỡ nợ. Chỉ số đo trên từng tuần của valid sẽ rất nhiễu.

## 2. Tỷ lệ vỡ nợ trôi theo thời gian (Hình 2, Hình 5)

| Giai đoạn | Tuần | Tỷ lệ vỡ nợ | Hồ sơ/tuần |
|---|---|---|---|
| ① | 0–35 | 2,78% | ~3.700 |
| ② | 36–63 | 4,00% (đỉnh tháng 02/2020: 4,87%) | ~4.400 |
| ③ | 64–91 | 2,20% | ~1.750 |

- Theo tập: train 3,30% · valid 3,60% · OOT 2,07%.
- Mức tăng ở giai đoạn ② kéo dài 28 tuần, vượt khỏi khoảng tin cậy 95% của giai đoạn ① → thay đổi thật, không phải nhiễu.
- Số hồ sơ và tỷ lệ vỡ nợ tăng cùng lúc (②), rồi giảm cùng lúc (③). Giả thuyết: chính sách duyệt vay nới lỏng rồi siết lại.
- OOT vỡ nợ thấp hơn có thể do: (a) siết duyệt sau cú sốc; (b) nhãn chưa "chín" vì hồ sơ cuối kỳ có ít thời gian quan sát; (c) chương trình giãn nợ thời COVID. Không tách được các nguyên nhân này → ghi vào Hạn chế.

## 3. Hệ quả cho cách làm mô hình

- **Chia theo thời gian, không chia ngẫu nhiên** (Bước 4). Chia ngẫu nhiên trộn 3 giai đoạn, cho kết quả đẹp giả tạo.
- **Dự kiến mô hình ước PD cao hơn thực tế trên OOT** (học ở mức 3,30%, OOT thực tế 2,07%) → kiểm tra calibration theo tuần ở Bước 9. Nếu đúng thì báo cáo như một phát hiện.
- **Gini theo tuần phải kèm khoảng tin cậy bootstrap** (Bước 9), vì có tuần chỉ vài ca vỡ nợ.
- **Valid trùng giai đoạn COVID**: giữ nguyên cách chia đã chốt trong config, báo cáo riêng tuần 64–70, ghi vào Hạn chế.
- **Không cân bằng lớp** (Bước 7): tỷ lệ vỡ nợ ~3% nhưng vẫn đủ ca vỡ nợ để học (~8 nghìn trên mẫu, ~40 nghìn trên bản full); PD phải là xác suất đúng nghĩa. Đánh giá bằng Gini, không dùng accuracy.

## 4. Missing trôi theo thời gian — `static_0` (Hình 3)

16/167 cột có tỷ lệ missing chênh > 30 điểm % giữa train và valid+OOT, gồm 3 kiểu:

- **A — Cột sinh ra muộn:** chỉ có dữ liệu từ tuần 10 (mã 4187xxx), 20 (4325xxx), 32 (4493xxx–4499xxx, 11 cột), 34 (4525xxx, 4 cột). Mã số trong tên cột càng lớn thì cột xuất hiện càng muộn → biến được bổ sung vào hệ thống theo đợt (giả thuyết).
- **B — Mất dữ liệu tạm thời:** nhóm FPD (`posfpd10lastmonth_333P`, `posfpd30lastmonth_3976960P`, `posfstqpd30lastmonth_3976962P`) trống 100% đúng 3 tuần 77–79 (23/06 → 13/07/2020) → lỗi nguồn dữ liệu.
- **C — Trôi dần:** `paytype_783L`, `paytype1st_925L` từ 0% missing ở train lên 27% ở OOT.
- Rủi ro: mô hình học "missing" như **proxy của thời gian** (missing ⇔ hồ sơ đầu 2019 ⇔ giai đoạn vỡ nợ thấp); điểm số nhảy khi nguồn dữ liệu bị mất.
- Xử lý: chưa loại ở bước này. Đưa danh sách 16 cột vào Bước 5 (leakage audit); giám sát missing bằng CSI ở Bước 10.

## 5. Từ điển cột — quy ước hậu tố

465 biến: L 187 · A 102 · M 63 · D 57 · P 33 · T 22, cộng 1 biến không có hậu tố (`score_940`, điểm tín dụng có sẵn).

- **P** (DPD, số ngày quá hạn): nhóm chỉ tiêu rủi ro chính; gộp bằng max/mean.
- **A** (số tiền): sum/max/mean.
- **D** (ngày): **đổi thành số ngày so với `date_decision`** (Bước 3). Ngày tuyệt đối gắn với thời điểm, mô hình sẽ học "giai đoạn" thay vì "rủi ro". Lưu ý `date_decision` đang ở dạng chữ (VARCHAR), phải ép kiểu trước.
- **M** (danh mục đã mã hoá): gộp nhóm hiếm thành OTHER, quy tắc học từ train.

## 6. `static_cb_0` (dữ liệu tín dụng + thuế): nguồn dữ liệu đổi phiên bản (Hình 4)

- 6/52 cột chênh > 30 điểm %.
- Nguồn bắt đầu được nối từ đầu 2019: tuần 0 có 95% hồ sơ không có dòng nào trong bảng, tuần 1–4 còn 11–16%, từ tuần 5 gần như đủ. Tổng cộng 26.183 hồ sơ (bản full) không có dữ liệu tín dụng → Bước 3 dùng `LEFT JOIN` và thêm cờ `has_cb`.
- **Kiểu D — đổi phiên bản cột:** nhóm dữ liệu **cơ quan thuế** (nằm trong `static_cb_0`) lưu cùng một chỉ tiêu ở 3 cột theo 3 giai đoạn, đổi khoảng tuần 34–40 (09–10/2019) và tuần ~66 (04/2020). Ví dụ `responsedate_1012D` → `responsedate_4527233D` → `responsedate_4917613D`; tương tự với `pmtcount_*`, `pmtaverage_*`, `assignmentdate_*`. Định nghĩa trong `feature_definitions.csv` giống nhau.
- Kiểm tra trước khi gộp (Bước 3): ở đoạn chồng lấn tuần 34–40, phiên bản 1 và 2 cho phân phối gần như nhau (`pmtcount` TB 5,77 vs 5,90; `pmtaverage` 9.553 vs 10.077). Phiên bản 3 không chồng lấn với phiên bản nào, và thang đo khác hẳn (`pmtcount` TB 13,1; `pmtaverage` 17.705) → **chỉ gộp phiên bản 1 + 2** bằng `COALESCE`, phiên bản 3 để riêng cho Bước 5 xem xét.
- `birthdate_574D` mất từ tuần ~34 nhưng trùng thông tin với `dateofbirth_337D` (luôn có) → giữ một cột.

## 7. Theo tuần hay theo tháng (Hình 5)

- Gộp theo tháng làm `n` tăng ~4 lần → sai số chuẩn giảm ~½ → hình mượt, 3 giai đoạn rõ hơn. Đổi lại, nó che chi tiết như tuần bắt đầu tăng (36) và cú sụt tuần 65–70.
- Tháng 04/2020 (1.644 hồ sơ) có khoảng tin cậy rất rộng. Tháng 10/2020 chỉ có 5 ngày dữ liệu (đến 05/10), không phải "sụt giảm". Khi báo cáo theo tháng (PSI ở Bước 10) phải ghi chú tháng không đầy đủ.

## Chuyển cho các bước sau

| Phát hiện | Việc cần làm | Bước |
|---|---|---|
| `date_decision` dạng chữ; cột D là ngày tuyệt đối | ép kiểu ngày; đổi cột D thành số ngày | 3 |
| 26 nghìn hồ sơ không có `static_cb_0` | `LEFT JOIN` + cờ `has_cb` | 3 |
| Cột thuế đổi phiên bản (kiểu D) | `COALESCE` phiên bản 1 + 2; phiên bản 3 để riêng | 3, 5 |
| Tỷ lệ vỡ nợ trôi 3 giai đoạn | chia theo tuần, không random split | 4 |
| 16 cột missing trôi (A/B/C) + cờ `has_cb` | kiểm tra proxy thời gian, adversarial validation | 5 |
| Tỷ lệ vỡ nợ ~3% | không class weight / oversampling | 7 |
| OOT vỡ nợ thấp hơn train | calibration theo tuần trên OOT | 9 |
| Valid nhỏ, trùng COVID | bootstrap CI; báo cáo riêng tuần 64–70; ghi Hạn chế | 9, 12 |
| Nhóm FPD mất dữ liệu 3 tuần | cảnh báo CSI/missing | 10 |
