# Label Quality Audit · TV3 dev Acer

## Hai kết luận

1. **ĐẠT để khóa phiên bản nhãn theo quy tắc cho nghiên cứu dev có điều kiện.** SQL độc lập tái tạo mọi trường đã kiểm trên 710.921 mint, gồm nhãn và exclude. Chưa phát hiện sai lệch hệ thống trong phép tính. A1, A2, A3 và C3 của bản dev được giữ nguyên khi chốt TV3 v1.0 ngày 16/12/2026. Nghiên cứu cần công bố độ nhạy và nói rõ đích là nhãn quy tắc TV3. **CHƯA ĐỦ BẰNG CHỨNG** để đóng băng nhãn như đại diện đã xác thực của kết cục sống thực ở giờ 24.
2. **CHƯA ĐỦ BẰNG CHỨNG tỷ lệ bất đồng dưới 5%.** Chưa có chuẩn độc lập hợp lệ hoặc kết quả chấm. Không có tỷ lệ lỗi đã đo và không phát hành cận trên thống kê từ phiếu rỗng. Đây là thiếu bằng chứng, chưa kết luận tỷ lệ lỗi cao. Còn **1.000 case** cố định cần hai người đánh giá độc lập sau khi chuẩn được thẩm định.

Nhãn TV3 không xác định hành vi gian lận. Mẫu số chính dùng mint giữ sau A1, không lọc open_t, chỉ train, validation và test dev trong tháng 8 UTC. Các kết quả không suy rộng ra token ngoài phạm vi quy tắc A1, toàn kỳ hay thời đoạn khác.

## 1. Kiểm công thức và phạm vi · ĐẠT

Lượt audit Acer dùng 4 GB DuckDB và tối đa 4 luồng, chạy tuần tự. Xác minh 101 file theo SHA-256 trước khi truy vấn. Nguồn quote là bản sao lâu dài, nguồn nhãn/features là lượt A1 2 luồng đã đối chứng 4 luồng. Dữ liệu gốc, repo, rule và gói v2 chỉ đọc. Mốc Git, môi trường, hash CSV và seed ở [manifest](AUDIT_MANIFEST.json). Gói chỉ kèm file tổng hợp.

Quét đủ 43 file trades_t4 và chỉ đưa mint được tạo trong dev vào tính lại. Có 60.378.072 dòng trong phạm vi trade của các mint này, còn 60.187.600 sau C3, chênh 190.472 dòng. 64.210 dòng có tx_index null trước C3 và xử lý theo thứ tự hiện hành. Không có hf_row thiếu, ví null, offset không khớp timestamp, trade trước tạo hoặc offset quá 24 giờ trong phạm vi truy vấn. Không có graduation trước tạo. Feed trade local theo footer đi tới 29/8 07:56:42 UTC, còn max timestamp sau C3 của mint dev là 28/8 23:48:27 UTC. Có 633 mint hụt đuôi theo mốc quy tắc này, tất cả đã exclude. 12 khoảng gaps dùng trong dev dựng lại khớp hai chiều.

Tái tính graduation, peak, last, drain, lệnh/ví muộn ngoài creator, peak 24 giờ, ba cột gap, exclude và label bằng SQL với khoá C3 độc lập. Cả 21 trường khớp. Bốn bảng features đều đủ mint, khớp label/exclude/outcome, open_t và sáu bộ đếm lịch sử creator/tên. Dùng range cửa sổ theo giây độc lập để kiểm thời điểm A2/A3. Trong tập chính có 417 mint vừa drain rồi graduate trong 24 giờ và 724 mint có graduation quan sát được sau 24 giờ. SQL không dùng hàm labels để dựng giá trị đối chứng. Dữ liệu trades vẫn là Parquet đã xử lý: phép thử không đối chiếu các giao dịch upstream thiếu hoặc sai từ trước C3.

| Split | Mint tổng | Exclude | Giữ | Nhãn 1 trong giữ | Không trade trong giữ | Mayhem trong giữ |
|---|---:|---:|---:|---:|---:|---:|
| History | 196.842 | 7.447 | 189.395 | 7.255 | 27.664 | 30.800 |
| Train | 230.204 | 10.861 | 219.343 | 8.472 | 29.891 | 34.925 |
| Purge | 38.358 | 1.328 | 37.030 | 1.542 | 4.053 | 5.611 |
| Val | 61.799 | 2.577 | 59.222 | 2.823 | 5.865 | 8.255 |
| Test dev | 183.718 | 16.278 | 167.440 | 6.864 | 17.907 | 28.715 |
| **Tập chính train/val/test** | **475.721** | **29.716** | **446.005** | **18.159** | **53.663** | **71.895** |

Toàn dev có 38.491 exclude duy nhất. Lý do có giao nhau gồm A1 16.853, graduate trong 5 giây 7.006, hụt đuôi 633, gap sớm 12.902, gap muộn 2.383. Có 1.265 mint mang nhiều lý do. Xem tổ hợp lý do từng split trong [bảng tổ hợp exclude](tables/exclusion_overlap.csv). Mẫu số chính có 427.846 nhãn 0 và 18.159 nhãn 1 (4,0715% dương).

| Mốc giây | Train open đang giữ | Val | Test dev |
|---|---:|---:|---:|
| 0 | 215.724 | 58.702 | 164.766 |
| 30 | 175.788 | 48.324 | 135.354 |
| 60 | 154.428 | 42.468 | 117.875 |
| 300 | 94.727 | 26.259 | 70.727 |

## 2. Chẩn đoán và độ nhạy · ĐẠT

Các tiêu chí được khóa trước trong [kế hoạch audit](PLAN.md). Cờ giao nhau và chỉ dùng để chẩn đoán. Tỷ lệ theo lớp, split, ngày UTC và mayhem có trong [bảng chẩn đoán chi tiết](tables/anomalies_split_day_mayhem.csv).

| Cờ | Nhãn 0 (N=427.846) | Nhãn 1 (N=18.159) |
|---|---:|---:|
| Hoạt động muộn mạnh ở nhãn 0 | 4.224 (0,99%) | — |
| Hồi phục sau drain ở nhãn 0 | 3.734 (0,87%) | — |
| Ít ví muộn ở nhãn 1 | — | 6.381 (35,14%) |
| Graduation có cờ bất thường | — | 556 (3,06%) |
| Tập trung vào một ví muộn | 928 (0,22%) | 208 (1,15%) |
| Gần một ngưỡng | 38.251 (8,94%) | 2.526 (13,91%) |
| **Có ít nhất một cờ** | **43.049 (10,06%)** | **8.785 (48,38%)** |

Hợp duy nhất có 51.834 mint. Trường hợp nhãn 1 ít ví muộn có thể do nhánh graduation hợp lệ theo rule. Phần mua creator dùng trường chẩn đoán đã lưu cùng tokens; không coi đây là bằng chứng độc lập. Giữ nguyên tất cả tham số khác khi thay từng tham số.

| Biến | Mức thử | 0→1 | 1→0 | Tỷ lệ dương của tập giữ mới |
|---|---|---:|---:|---:|
| Sàn SOL | 0 / 0,05 / 0,1 / 0,2 / 0,5 | 288 / 41 / 0 / 0 / 0 | 0 / 0 / 0 / 64 / 222 | 4,136% / 4,081% / 4,071% / 4,057% / 4,022% |
| Lệnh muộn | 3 / 5 / 10 | 2.135 / 0 / 0 | 0 / 0 / 2.786 | 4,550% / 4,071% / 3,447% |
| Ví muộn | 2 / 3 / 5 | 240 / 0 / 0 | 0 / 0 / 925 | 4,125% / 4,071% / 3,864% |
| Drain | 0,5% / 1% / 2% / 5% | 1.145 / 0 / 0 / 0 | 0 / 0 / 1.301 / 3.265 | 4,328% / 4,071% / 3,780% / 3,339% |

Giảm ngưỡng gap muộn xuống 30 phút đưa 39.231 mint ra, còn 406.774, tỷ lệ dương 4,078%. Tăng lên 120 phút đưa 1.699 mint vào, thành 447.704, tỷ lệ dương 4,067%. Cả hai có 0 đổi nhãn trong phần giao. [Bảng sensitivity.csv](tables/sensitivity.csv) lưu tỷ lệ đổi từng lớp, tỷ lệ dương trên phần giao và thống kê từng split. Tất cả năm mốc gốc tái tạo baseline. Tăng drain lên 5% làm 17,98% lớp dương gốc đổi nhãn; tăng lệnh lên 10 làm 15,34% đổi. Đây là độ nhạy, không phải lỗi nhãn. Không chọn tham số từ test dev.

Phép kiểm riêng trên tv3check2 trước A1 cho 368 mint trước exclude và 363 qua exclude cũ, hoặc 268 và 264 trong train/val/test dev. Không cộng các số đó vào lỗi tập sau A1.

## 3. Chuẩn độc lập · CHƯA ĐỦ BẰNG CHỨNG

Nguồn local gồm create, reserve quote, trade bonding curve, graduate, gaps, tokens/features và pilot đã biết dùng cùng nguồn quy tắc. Không có nguồn độc lập bao phủ thanh khoản có thể giao dịch quanh 24 giờ và venue sau graduation. Graduate ghi nhận chuyển trạng thái, thiếu trade không xác nhận kết cục. Không dùng dự đoán, thay ngưỡng hoặc tự chấm cho chuẩn.

SRSWOR dùng seed 20261216, sắp theo mint và rút lớp 0 trước lớp 1. N0=427.846, n0=500, N1=18.159, n1=500. Phiếu đã xáo thứ tự và bảng khóa được giữ riêng, không có trong gói. Xem [hướng dẫn thẩm định](BLIND_REVIEW.md). Chỉ dùng các phiếu với bằng chứng thu theo quy trình độc lập đã khóa trước mở mù. Còn 1.000 case, tương đương 2.000 lượt chấm ban đầu nếu có hai người, sau đó phân xử bất đồng. Lớp dương cần báo rủi ro riêng vì trọng số quần thể thấp. Chưa đo đồng thuận hay tỷ lệ sai từng lớp.

finite_bounds.py tính cận siêu bội một phía dùng k=e+u, alpha 0,025 mỗi lớp, tổng trọng số Bonferroni ít nhất 95%. Sáu test gồm vét cạn bài toán nhỏ, mẫu toàn lớp, 0 lỗi, toàn chưa rõ, lớp lệch mạnh và điểm bằng đúng ngưỡng số học. Chỉ báo dưới 5% nếu chuẩn đã xác thực và U<0,05 trước làm tròn. Không dùng số của unittest làm ước lượng dev. Tham chiếu do đề bài cung cấp [phân phối siêu bội](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Hypergeometric.html) và [Bonferroni](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm).


Tối đa 3.265/446.005 nhãn đổi, khoảng 0,732%, khi đổi từng ngưỡng theo bảng.

Xem [cách tái lập audit](REPRODUCE.md) và [rule TV3 v1.0](../../../docs/TV3_RULE_v1.0.md).
