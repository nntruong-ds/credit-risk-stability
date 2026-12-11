# Ví dụ MINH HOẠ bằng VND — champion vs challenger (chỉ valid, mọi số là giả định)

Valid tuần 60–74: 124.132 hồ sơ, tỷ lệ vỡ nợ 3,65% (giai đoạn vỡ nợ CAO hơn train và OOT). Quy mô giả định: **1.000 tỷ VND giải ngân**. Margin 0,10, LGD 0,65 (giả định Bước 8). Không phải dữ liệu hay lợi nhuận của ngân hàng nào.

Cùng tỷ lệ duyệt 96,4%: LightGBM nhận thêm 2.393 hồ sơ scorecard từ chối (vỡ nợ 10,0%) và loại 2.393 hồ sơ scorecard duyệt (vỡ nợ 26,0%).

| Trên 1.000 tỷ VND giải ngân | Scorecard (champion) | LightGBM (challenger) | Chênh |
|---|---:|---:|---:|
| Lỗ thực tế do vỡ nợ (tỷ) | -25,8 | -21,4 | +4,4 |
| Lỗ kỳ vọng theo PD của mô hình (tỷ) | -17,1 | -20,5 | — |
| Lợi nhuận thực tế (tỷ) | +70,2 | +75,3 | **+5,1** |

CI 95% của chênh lợi nhuận (bootstrap theo tuần): +3,4 … +6,5 tỷ.

## Độ nhạy theo giả định (chênh lợi nhuận LightGBM − scorecard, tỷ VND / 1.000 tỷ)

| Margin \ LGD | 0,45 | 0,65 | 0,85 |
|---|---:|---:|---:|
| 0,06 | +3,5 (+2,3…+4,5) | +4,8 (+3,2…+6,3) | +6,2 (+4,1…+8,1) |
| 0,10 | +3,8 (+2,5…+4,9) | +5,1 (+3,4…+6,7) | +6,5 (+4,3…+8,4) |
| 0,14 | +4,0 (+2,7…+5,2) | +5,4 (+3,6…+7,0) | +6,8 (+4,5…+8,8) |

**Cách đọc:** chênh dương = LightGBM có lãi hơn ở CÙNG tỷ lệ duyệt. Con số chỉ để minh hoạ quy mô, không phải dự báo lợi nhuận; trên OOT (Bước 9) chỉ báo cáo swap-set theo tỷ lệ vỡ nợ, không quy ra tiền.
Lỗ kỳ vọng (1,71%) so với lỗ thực tế (2,58%) trên dư nợ: valid là giai đoạn vỡ nợ cao, PD được neo theo mức tuần 0–74 nên lệch là có thể.
