# Changelog

## Gói v3 · Rule TV3 v1.0 · 16/12/2026

- Chốt A1/A2/A3/C3 cho đồ án theo đầu ra dev A1 đã kiểm exact ở 2/4 luồng.
- Cập nhật [công thức, UTC, split, exclude và open_t](TV3_RULE_v1.0.md) cùng mẫu số và tài liệu chất lượng nhãn. Bổ sung audit, độ nhạy, CSV và công cụ tái lập.
- Giữ code, test pipeline, schema và bảng dev từ gói v2. Không dựng lại dữ liệu, không chạy final, model, TV4 hay Lambda.
- 1.000 mẫu mù còn chưa thẩm định. Revision HF thực dùng còn thiếu bằng chứng. Chốt phiên bản không phải phê duyệt PR của cả nhóm.

## Gói v2 · đối chứng trước ngày chốt

- Thử A1 trên dev, tạo nguồn quote lâu dài, đối chứng 2/4 luồng và kiểm A2/A3/C3. Trạng thái thử nghiệm của A1 thuộc giai đoạn trước v1.0.
