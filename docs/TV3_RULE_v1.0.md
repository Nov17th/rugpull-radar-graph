# TV3 v1.0 · Quy tắc nhãn Web Mining

**Chốt ngày 16/12/2026.** TV3 v1.0 là phiên bản quy tắc cho đồ án. V3 là phiên bản gói bàn giao. Người dùng chốt A1, A2, A3 và C3 theo bản dev A1 đã đối chứng 2/4 luồng. Quyết định này không phải phê duyệt PR của cả nhóm.

## Đơn vị và phạm vi

Đơn vị là một mint duy nhất. Thời gian tính bằng giây UTC theo epoch. Cửa sổ tạo dev [10/8,28/8/2026), gồm history [10/8,15/8), train [15/8,21/8), purge [21/8,22/8), validation [22/8,24/8), test dev [24/8,28/8). History và purge không tính điểm; purge theo created_ts. Mốc features là 0, 30, 60 và 300 giây. Mốc 0 xét giao dịch đúng giây tạo. Biến trade tại mốc t chỉ dùng offset_s ≤ t. real_sol, sol và peak dùng SOL sau quy đổi 10⁹ đơn vị gốc; A1 đọc reserve nguyên lúc tạo.

## A1, nhãn, loại và open_t

- **A1.** Đủ điều kiện quote SOL khi virtual_sol_reserves lúc tạo đúng **30.000.000.000** đơn vị gốc. Join reserve một-một theo mint. Lượt v1.0 nghiêm ngặt dừng khi thiếu cột, mất mint, khóa trùng/null hoặc reserve NULL trong cửa sổ nhãn. Bộ dựng đi kèm bật TV3_REQUIRE_RESERVE=1. Đường gọi legacy ngoài chế độ này không phải lượt v1.0. Với reserve khác ngưỡng, giữ bản ghi và số lần tạo, loại mint khỏi train/eval và loại các kết cục khỏi history. Giá trị label đã tính vẫn giữ trong bảng kiểm toán.
- **Nhãn.** grad_24h là graduation đã quan sát với graduated_ts − created_ts ≤ 86.400 giây. drained_1h đúng nếu trong [0,3.600] có trade, peak real_sol >0 và real_sol của trade cuối ≤1% peak giờ 1. Tính cả trade creator cho drain. Label = 1 nếu grad_24h hoặc nếu không drain, có ≥5 trade từ ≥3 ví khác creator trong (3.600,86.400] và max real_sol trong 24 giờ ≥0,1 SOL. Còn lại label = 0.
- **Exclude.** Đúng nếu reserve khác 30 tỷ, graduation trong 5 giây đầu kể cả đúng biên, created_ts+86.400 vượt mốc trade có thể quan sát theo pipeline, có phần giao >0 phút với gap giờ đầu, hoặc tổng phần giao gap với giờ 1–24 ≥60 phút. Trade gap tính từ 300 giây. Create gap từ 600 giây trong 5 ngày trước tạo chỉ dùng cho histgap_h, đơn vị giờ.
- **Open.** open_t=1 khi graduation chưa xảy ra ở created_ts+t và (real_sol_max=0 hoặc real_sol_now >1% real_sol_max). Hai reserve chỉ tính tới checkpoint. Train/eval tại t cần exclude=false và open_t=1. Mẫu số chính của audit chỉ dùng exclude=false trong train/validation/test dev, không lọc open_t.

## A2, A3 và C3

- **A2.** Drain được biết tại drain_ts=created_ts+3.600. Graduation tương lai không xóa drain đã biết. outcome_ts là graduated_ts cho grad_24h, drain_ts cho mint drain không graduate trong 24 giờ, và created_ts+86.400 cho trường hợp khác. rug_ts chỉ tham chiếu trade cuối giờ một. Outcome của chính token là metadata ngoài predictors.
- **A3.** History creator và tên chỉ đếm kết cục của nguồn exclude=false, đã quan sát trong [created_ts đích−432.000, created_ts đích). Đúng giây đích không tính. Graduation có thể sau 24 giờ của nguồn nếu nằm trong độ phủ quan sát; sự kiện đó không đổi nhãn 24 giờ hay tự tạo survival. Sự kiện tạo và bộ đếm tạo giữ nguyên.
- **C3.** Khóa dedup là (mint, wallet, slot, tx_index, is_buy, sol), giữ lần đầu theo tên tệp nguồn và hf_row. Sau dedup dùng (slot, tx_index với NULL xếp cuối, tên file nguồn, hf_row) để sắp thứ tự. Các khóa này tạo kết quả tái lập. Thứ tự chỉ dẫn on-chain gốc chưa được xác nhận từ các cột này.

Nhãn là đại diện theo quy tắc cho nghiên cứu dev. Chưa có xác nhận gian lận, kết cục sống thực hay tỷ lệ lỗi dưới 5%. Xem [Audit và độ nhạy](../tools/tv3/audit/REPORT_LABEL_QUALITY_TV3.md).
