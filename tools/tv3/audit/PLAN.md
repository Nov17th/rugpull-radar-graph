# Kế hoạch khóa trước khi đo

Chỉ TV3 dev A1, [10/8,28/8/2026) UTC. Mẫu số chính gồm mint duy nhất giữ sau A1 trong train [15,21), val [22,24), test dev [24,28). Bốn tập open báo riêng. Không dùng final, mô hình, mạng hoặc nguồn kết cục ngoài phạm vi. Không sửa rule hay nguồn. DuckDB tối đa 4 GB, 4 luồng, từng pha tuần tự.

1. Đối chiếu SHA-256, kiểu, khóa, UTC và độ phủ. Quét 43 trades_t4 và tính lại từng mint bằng SQL độc lập. Kiểm C3, sàn, late, graduation, drain, gaps, exclude, label. Đối chiếu files features và lịch sử A2/A3 qua tính lại cửa sổ sự kiện.
2. Nhóm chẩn đoán khóa trước: label 0 có ≥10 lệnh và ≥5 ví ngoài creator muộn; label 0 đã drain và peak muộn ≥0,1 và >10% peak giờ 1; label 1 có <3 ví ngoài creator muộn; graduate trong 24 h và peak <0,1 hoặc phần mua của creator ≥50% hoặc graduate sau drain; một ví chiếm ≥80% ít nhất 5 lệnh ngoài creator muộn; gần ngưỡng (peak 0,08–0,12; lệnh 4–6; ví 2–4; tỷ số 0,008–0,012; gap muộn 50–70 phút). Báo cờ riêng, hợp duy nhất, lớp/split/ngày/mayhem. Tính một biến mỗi lượt như yêu cầu. Gap báo giao mẫu và ra/vào tách riêng. Đối chiếu 363/264 trên nguồn cũ.
3. Kiểm kê chuẩn độc lập. Nếu thiếu, rút SRSWOR 500 mint mỗi lớp theo mint đã sort, np.random.default_rng(20261216), lấy lớp 0 trước. Giữ danh sách riêng và phiếu mù xáo thứ tự; không tự chấm.
4. Cận siêu bội chính xác với k=e+u, Bonferroni 0,025 mỗi lớp, tổng trọng số. Kiểm thử vét cạn, tổng điều tra, 0 lỗi, toàn chưa rõ và hai lớp lệch mạnh. Chỉ kết luận dưới 5% khi có chuẩn hợp lệ và cận dưới ngưỡng trước làm tròn. Đánh giá đóng băng rule tách khỏi tỷ lệ lỗi độc lập.
