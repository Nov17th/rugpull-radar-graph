# Phiếu mù và chuẩn kết cục TV3

Chưa có chuẩn kết cục độc lập hợp lệ cho 1.000 mint cố định. Token, quote, trades bonding curve, graduate và các bảng pilot dev thuộc cùng hệ nguồn hoặc dùng chính quy tắc đang kiểm. Một sự kiện graduate chỉ xác nhận chuyển trạng thái. Thiếu bằng chứng về thị trường sau graduate và độ phủ nguồn độc lập ở 24 giờ. Không tự suy ra kết cục từ việc thiếu trade hoặc từ reserve bằng 0. Không dùng nhãn, dự đoán, tham số nhãn, lịch sử admission, nhóm bất thường hay kiểm tra độ nhạy làm chuẩn.

## Trước khi giao phiếu

Bảng khóa và phiếu đã tạo được giữ ngoài ZIP và ngoài vùng người chấm. Bảng khóa chứa mint và nhãn gốc; không chia sẻ qua chat. Các phiếu reviewer_1.csv, reviewer_2.csv và adjudication.csv dùng ID sinh sau khi xáo mẫu, không chứa nhãn, lớp mẫu hay lý do loại. Người chuẩn bị bằng chứng dùng khóa ánh xạ để tạo hồ sơ theo ID từ nguồn độc lập được duyệt sau. Giữ nguyên danh sách mẫu, kể cả trường hợp không có bằng chứng. Không đưa mẫu chẩn đoán vào mẫu ngẫu nhiên.

Trước mở mù, hai người thống nhất và ghi phiên bản tiêu chí. Đích đánh giá là tình trạng thị trường có thể giao dịch thực chất quanh đúng 24 giờ sau tạo, bằng bằng chứng độc lập có độ phủ thời gian và thị trường phù hợp. Ghi thời điểm quan sát, địa điểm hoặc venue nếu có, dấu hiệu thanh khoản thực thi, thời điểm và mức độc lập của giao dịch, giao dịch tập trung hoặc tự giao dịch nếu có căn cứ. Với graduate, cần bằng chứng bao phủ venue sau chuyển trạng thái. Xác định thời lượng quanh mốc 24 giờ và tiêu chí tin cậy của nguồn trước khi chấm, giữ như nhau giữa các case. Không dùng ngưỡng số lệnh, số ví, reserve hoặc sàn từ pipeline để chấm. Không suy luận gian lận.

## Điền phiếu

- alive: có bằng chứng độc lập rằng token giao dịch được với thanh khoản thực chất ở mốc đánh giá.
- dead: có bằng chứng độc lập về mất khả năng giao dịch hoặc thanh khoản ở mốc đánh giá, kèm chứng minh nguồn bao phủ các venue phù hợp.
- unclear: dữ liệu mâu thuẫn, thiếu bằng chứng, thiếu độ phủ hoặc chỉ thấy chuyển trạng thái graduate. Nêu lý do.
- Ghi đường dẫn hoặc mã tham chiếu bằng chứng nội bộ, đánh giá độ phủ quanh 24 giờ và bằng chứng sau graduate, nếu áp dụng.
- Hai người chấm riêng và không xem phiếu của nhau. Người phân xử thứ ba xem các case bất đồng sau khi cả hai đã chấm. Lưu lý do và hồ sơ gốc. Case chưa được phân xử hoặc thiếu một phiếu tính chưa rõ. Báo số phiếu đôi, tỷ lệ nhất trí và số bất đồng.

Chỉ sau khi chuẩn được đánh giá hợp lệ, chạy python -B tools/finite_bounds.py --review-dir <thư-mục-riêng> --reference-validated. Cận trên dùng e+u cho từng lớp và trọng số kích thước lớp. Không chạy trên phiếu rỗng để tạo một số đo. 51/51 test của pipeline ở đợt trước không cung cấp chuẩn độc lập cho phép đo này.
