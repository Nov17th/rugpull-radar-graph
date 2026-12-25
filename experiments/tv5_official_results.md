# TV5 Web Mining

## Tóm tắt để ghép vào báo cáo nhóm

TV5 xây crawler và bảng đặc trưng nội dung theo khóa mint để dùng cùng bảng đặc trưng nền và đồ thị. Ở mốc 0s, độ phủ là 44,91% trên train, 50,34% trên validation và 73,97% trên final. Trên cùng tập con validation có metadata, PR-AUC tăng 0,0082 ở 0s và 0,0059 ở 60s, có ý nghĩa sau hiệu chỉnh Holm. Khi tính toàn bộ validation, mức tăng ở 0s là 0,0047 và vẫn có ý nghĩa sau hiệu chỉnh. Kết quả cho thấy metadata có giá trị bổ sung rõ nhất ở mốc chấm sớm nhất.

Khi chỉ xét các cặp CID và đường dẫn chưa từng có trong train, mức tăng vẫn có ý nghĩa ở 0s và 60s, lần lượt là 0,0085 và 0,0061. Bản thử giữ nhóm URI/tên khi thiếu JSON cho kết quả thay đổi theo mốc và không có mức tăng rõ ràng trên toàn bộ validation sau hiệu chỉnh Holm.

Mô hình có metadata đã xuất bốn file dev và bốn file final theo định dạng chung của nhóm. Replay cục bộ trên 400 token validation mỗi mốc có p95 từ 2,60 đến 3,80 ms ở tầng tra cứu đặc trưng đã tính và chấm điểm. Điểm của từng seed trong replay khớp với điểm batch đã xuất.

## Crawler và độ phủ

Crawler đọc URI được lưu khi token tạo, chuẩn hóa CID và giữ đường dẫn tệp để dùng lại nội dung giữa các token trỏ tới cùng tài nguyên. Với URI IPFS, crawler lấy JSON theo CID qua gateway hoặc nút IPFS cục bộ. Với URI chứa JSON nhúng, crawler giải mã trực tiếp. Với URL có thể thay đổi, chỉ bản lưu có từ trước hoặc tại mốc chấm mới hợp lệ cho dự đoán lịch sử.

Đặc trưng nội dung gồm nhóm host của URI gốc, số tên token khác trùng mẫu trong 24 giờ trước đó, sự hiện diện của mô tả và các liên kết website, X, Telegram. Khi có metadata, giá trị 0 của một cờ có nghĩa là trường tương ứng không xuất hiện. Khi thiếu metadata hợp lệ, mô hình nhận giá trị khuyết cho nhóm đặc trưng nội dung.

Độ phủ là tỷ lệ token có metadata hợp lệ trong số token còn mở, đủ điều kiện và có đặc trưng đồ thị. Tập token còn mở thay đổi giữa các mốc nên mẫu số được tính riêng ở mỗi mốc.

| Tập | Mốc | Có metadata | Đủ điều kiện | Độ phủ |
|---|---:|---:|---:|---:|
| train | 0s | 96,879 | 215,724 | 44.91% |
| train | 30s | 80,929 | 175,788 | 46.04% |
| train | 60s | 70,460 | 154,428 | 45.63% |
| train | 300s | 43,143 | 94,727 | 45.54% |
| validation | 0s | 29,549 | 58,702 | 50.34% |
| validation | 30s | 24,532 | 48,324 | 50.77% |
| validation | 60s | 21,262 | 42,468 | 50.07% |
| validation | 300s | 13,031 | 26,259 | 49.62% |
| final | 0s | 441,095 | 596,280 | 73.97% |
| final | 30s | 353,648 | 469,133 | 75.38% |
| final | 60s | 304,077 | 405,893 | 74.92% |
| final | 300s | 192,790 | 261,133 | 73.83% |

Hàng đợi cho ba tập có 396.356 cặp CID và đường dẫn riêng biệt. Bảng sau đếm mỗi cặp một lần theo nguồn phục hồi được ghi trong cache, kể cả khi nhiều token trỏ tới cùng cặp.

| Nguồn phục hồi | Số cặp CID và đường dẫn |
|---|---:|
| Kubo cục bộ trên Windows | 266.412 |
| 4EVERLAND | 95.173 |
| Orbitor | 32.125 |
| Filebase | 94 |
| Cache từ pilot | 2.256 |
| Chưa có metadata hợp lệ sau các lượt thử | 296 |

## So sánh trên validation

Hai bản GBT dùng cùng token train từ 15–20/8, cùng đồ thị TV4 và cùng tập validation có metadata từ 22–23/8 theo UTC. Cấu hình từng bản được chọn theo PR-AUC trên validation bằng cùng lưới tham số. Điểm là trung bình của ba seed. Khoảng tin cậy dùng 1.000 lượt bootstrap ghép cặp theo khối một giờ, giữ nguyên cặp điểm của mỗi token trong từng lượt lấy mẫu.

| Mốc | Token val | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |
|---|---:|---:|---:|---:|---|
| 0s | 29,549 | 0.2956 | 0.3037 | +0.0082 | [+0.0031, +0.0131] |
| 30s | 24,532 | 0.3790 | 0.3844 | +0.0055 | [-0.0007, +0.0115] |
| 60s | 21,262 | 0.4300 | 0.4358 | +0.0059 | [+0.0022, +0.0094] |
| 300s | 13,031 | 0.5830 | 0.5817 | -0.0013 | [-0.0053, +0.0029] |

Mức tăng trên tập validation có metadata rõ nhất ở 0s và 60s, với p hiệu chỉnh Holm xấp xỉ 0,008 ở cả hai mốc. Khoảng tin cậy của mức chênh ở 30s và 300s đều chứa 0. Kết quả này dùng để so sánh trong giai đoạn phát triển; tập final được chấm bằng cấu hình đã chốt trên dev.

## Dự đoán final

Bản GBT + đồ thị + metadata dùng cấu hình đã chốt trên dev. File final có điểm validation để chọn ngưỡng theo quy ước nhóm và điểm final chưa gắn nhãn.

## Ví dụ truy vết một token trên validation

Token `Gm5QWEuEpY2NuVG9CcPSeWBwJrSWDuLV8qN9KXDzpump` được tạo lúc 00:00:02 UTC ngày 22/8/2026. Đây là token tạo sớm nhất trong tập validation có metadata và được chấm ở cả bốn mốc. Metadata có mô tả và website, với cờ X và Telegram bằng 0. Số tên khác trùng mẫu trong 24 giờ trước đó là 0. Nhãn quan sát của token là sống sót.

| Mốc | Điểm sống sót GBT + đồ thị | Điểm sống sót GBT + đồ thị + metadata |
|---|---:|---:|
| 0s | 0,1103 | 0,1252 |
| 30s | 0,1350 | 0,1234 |
| 60s | 0,1616 | 0,1317 |
| 300s | 0,2252 | 0,2024 |

Ví dụ minh họa cách nối metadata vào cùng một token theo khóa mint và cách điểm thay đổi ở từng mốc. Bảng PR-AUC tóm tắt ảnh hưởng trên toàn bộ mẫu so sánh.

[Demo Kibana TV5](http://127.0.0.1:15601/app/dashboards#/view/rugpull-radar-tv5-replay) trình bày bốn ca dev test (`POOPINS`, `CALL`, `Marvin`, `LARP`). Chọn từng token và mốc để xem `TrustRank`, `BadRank`, thay đổi điểm rủi ro (`Δ risk`) khi bỏ từng ví khỏi đặc trưng đồ thị, cờ metadata và trường hợp `LARP` đã graduate ở giây thứ 40. Toàn bộ 16 cặp token–mốc đã được đối chiếu khớp 41 cột đồ thị TV4 (`max |Δ| ≤ 2.22e-16`) và điểm TV5 đã khóa. Có [ảnh dự phòng cho slide](tv5_kibana_demo.png) và [hướng dẫn nạp dashboard](../docs/TV5.md#khởi-động-và-nạp-lại-cho-mọi-thành-viên).

<!-- TV5 report checks start -->
## Kiểm tra bổ sung trên validation

### Độ phủ theo loại URI ở 0s

Crawler tái sử dụng metadata khi trùng CID và đường dẫn. Nội dung từ HTTP có thể thay đổi chỉ được dùng khi có bản lưu đúng thời điểm. Bảng dưới tính trên token còn mở, hợp lệ và có graph features.

| Tập | Loại URI | Số token | Metadata dùng được |
|---|---|---:|---:|
| train | URI HTTP không có CID | 117,953 | 0 |
| train | IPFS theo CID | 97,201 | 96,871 |
| train | URI thiếu hoặc không nhận dạng được | 562 | 0 |
| train | JSON nhúng trong URI | 8 | 8 |
| validation | IPFS theo CID | 29,571 | 29,549 |
| validation | URI HTTP không có CID | 29,056 | 0 |
| validation | URI thiếu hoặc không nhận dạng được | 75 | 0 |
| final | IPFS theo CID | 441,238 | 441,078 |
| final | URI HTTP không có CID | 154,365 | 0 |
| final | URI thiếu hoặc không nhận dạng được | 657 | 0 |
| final | JSON nhúng trong URI | 20 | 17 |

Kiểm tra pilot cho thấy `metadata.j7tracker.io` gặp lỗi phân giải DNS ở 298 lượt kiểm tra. Đây là quan sát tại lúc crawl pilot. Với các URI IPFS, gateway khác hoặc nút IPFS cục bộ có thể phục hồi nội dung theo cùng CID.

### Kết quả trên toàn bộ validation

Dùng mô hình đã chọn trong thí nghiệm chính và giữ cả token thiếu metadata ở từng mốc. Kết quả phản ánh hiệu năng trên toàn bộ token validation đủ điều kiện trong tập dev. Cấu hình đã được lựa chọn trên val, nên cả hai bảng val phục vụ phân tích phát triển.

| Mốc | Số token | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |
|---|---:|---:|---:|---:|---|
| 0s | 58,702 | 0.2715 | 0.2762 | +0.0047 | [+0.0012, +0.0079] |
| 30s | 48,324 | 0.4152 | 0.4184 | +0.0032 | [-0.0010, +0.0072] |
| 60s | 42,468 | 0.4718 | 0.4751 | +0.0033 | [-0.0002, +0.0066] |
| 300s | 26,259 | 0.6432 | 0.6431 | -0.0001 | [-0.0028, +0.0029] |

Trên toàn bộ validation, mức tăng còn có ý nghĩa sau hiệu chỉnh Holm ở 0s.

Ở 0s, tỷ lệ sống sót của nhóm có metadata là 6.15%, so với 3.44% ở nhóm thiếu metadata. Bảng tập con đo tín hiệu bổ sung khi có metadata. Bảng còn lại đo hiệu năng trên toàn bộ validation.

### Validation trên CID và đường dẫn chưa gặp trong train

Lọc các token validation có IPFS theo CID và loại các cặp CID cùng đường dẫn đã xuất hiện trong tập train tại cùng mốc. Hai mô hình và điểm dự đoán giữ nguyên từ phép so sánh chính. Phép đối chứng kiểm tra mức tăng khi nội dung được tham chiếu bằng một cặp CID và đường dẫn mới với train.

| Mốc | Token có cặp mới | Cặp mới riêng biệt | PR-AUC đồ thị | PR-AUC đồ thị + metadata | Δ | KTC 95% |
|---|---:|---:|---:|---:|---:|---|
| 0s | 28,785 | 24,162 | 0.2997 | 0.3082 | +0.0085 | [+0.0032, +0.0138] |
| 30s | 24,020 | 20,858 | 0.3824 | 0.3884 | +0.0060 | [-0.0004, +0.0115] |
| 60s | 20,884 | 18,577 | 0.4328 | 0.4389 | +0.0061 | [+0.0026, +0.0095] |
| 300s | 12,900 | 11,937 | 0.5851 | 0.5834 | -0.0018 | [-0.0063, +0.0023] |

Sau hiệu chỉnh Holm, mức tăng trên các cặp CID và đường dẫn mới có ý nghĩa ở 0s, 60s.

### Đóng góp của hai nhóm đặc trưng

Hai bản bổ sung chỉ chạy trên dev. Nhóm URI/tên gồm host và mẫu tên lặp trong 24 giờ trước đó. Nhóm JSON gồm cờ có mô tả và liên kết X, website, Telegram. Các bản chọn tham số bằng cùng lưới GBT và đều được so trên cùng tập con validation có metadata. Quy tắc xử lý giá trị khuyết giống phép so sánh chính. Bảng này trình bày PR-AUC khám phá.

| Mốc | Đồ thị | + URI/tên | + JSON | + Cả hai nhóm |
|---|---:|---:|---:|---:|
| 0s | 0.2956 | 0.2948 | 0.3045 | 0.3037 |
| 30s | 0.3790 | 0.3856 | 0.3801 | 0.3844 |
| 60s | 0.4300 | 0.4257 | 0.4333 | 0.4358 |
| 300s | 0.5830 | 0.5825 | 0.5833 | 0.5817 |

Các bản có PR-AUC cao nhất trong kiểm tra này là JSON ở 0s, URI/tên ở 30s, cả hai nhóm ở 60s, JSON ở 300s.

### Độ trễ replay cục bộ

Phát lại tuần tự các token của ngày 22/8 UTC theo thời gian tạo, trên máy đã nạp sẵn mô hình. Đo từ lúc tra cứu một dòng đặc trưng đã tính theo mint đến lúc thu đủ điểm của ba seed. Đối chiếu từng điểm với file batch dev đã xuất.

| Mốc | Lượt chấm | p50 (ms) | p95 (ms) | Sai lệch tối đa so với batch |
|---|---:|---:|---:|---:|
| 0s | 400 | 2.89 | 3.80 | 0 |
| 30s | 400 | 2.47 | 2.72 | 0 |
| 60s | 400 | 2.55 | 2.75 | 0 |
| 300s | 400 | 2.36 | 2.60 | 0 |

Phép đo dành cho tầng chấm điểm tại máy cục bộ với các bảng đặc trưng đã có. Độ trễ đầu cuối của hệ thống nhóm cần mốc thời gian từ lúc nhận sự kiện đến lúc điểm được ghi ra.
<!-- TV5 report checks end -->
<!-- TV5 missing metadata check start -->
## Giữ tín hiệu có sẵn khi thiếu JSON

Host của URI và mẫu tên 24 giờ đều lấy được từ dữ liệu khi tạo token. Bản thử giữ các cột này khi crawler thiếu JSON, còn bốn cờ mô tả và liên kết tiếp tục là giá trị khuyết. Dùng lại tham số, số vòng và ba seed của mô hình TV5 đã chốt, rồi fit lại trên cùng tập train để kiểm tra đúng thay đổi trong cách xử lý dữ liệu.

| Mốc | Tập con | Token | PR-AUC bản đã chốt | PR-AUC bản giữ URI/tên | Δ | KTC 95% |
|---|---|---:|---:|---:|---:|---|
| 0s | Toàn bộ val | 58,702 | 0.2762 | 0.2772 | +0.0010 | [-0.0005, +0.0027] |
| 0s | Thiếu JSON | 29,153 | 0.2288 | 0.2308 | +0.0020 | [-0.0006, +0.0051] |
| 0s | Có JSON | 29,549 | 0.3037 | 0.3046 | +0.0008 | [-0.0013, +0.0031] |
| 30s | Toàn bộ val | 48,324 | 0.4184 | 0.4182 | -0.0002 | [-0.0027, +0.0024] |
| 30s | Thiếu JSON | 23,792 | 0.4786 | 0.4804 | +0.0018 | [-0.0024, +0.0064] |
| 30s | Có JSON | 24,532 | 0.3844 | 0.3827 | -0.0017 | [-0.0047, +0.0015] |
| 60s | Toàn bộ val | 42,468 | 0.4751 | 0.4716 | -0.0035 | [-0.0063, -0.0004] |
| 60s | Thiếu JSON | 21,206 | 0.5424 | 0.5386 | -0.0039 | [-0.0092, +0.0015] |
| 60s | Có JSON | 21,262 | 0.4358 | 0.4324 | -0.0034 | [-0.0067, +0.0003] |
| 300s | Toàn bộ val | 26,259 | 0.6431 | 0.6438 | +0.0007 | [-0.0011, +0.0027] |
| 300s | Thiếu JSON | 13,228 | 0.7331 | 0.7339 | +0.0007 | [-0.0026, +0.0038] |
| 300s | Có JSON | 13,031 | 0.5817 | 0.5827 | +0.0010 | [-0.0016, +0.0039] |

Mức chênh trên toàn bộ validation ở cả bốn mốc có p hiệu chỉnh Holm từ 0,05 trở lên.

Bảng là đối chứng trên dev. Bộ điểm đã bàn giao dùng cấu hình TV5 được chốt trước lượt thử này.
<!-- TV5 missing metadata check end -->
