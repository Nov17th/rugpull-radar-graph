# Tóm tắt cho nhóm · Rule TV3 v1.0

Ngày 16/12/2026, người dùng chốt A1, A2, A3 và C3 cho đồ án TV3 theo bản dev A1 đã kiểm 2/4 luồng. [Công thức và phạm vi](TV3_RULE_v1.0.md) ghi đơn vị, biên UTC, split, checkpoints, exclude và open_t. Bản này là gói v3; quyết định chốt không hàm ý nhóm đã duyệt PR.

- Đối chứng từ Parquet đã xử lý trên 710.921 mint cho 0 lệch ở 21 trường. Tập chính có 446.005 mint sau exclude, không lọc open_t, trong đó 18.159 nhãn dương.
- Khi đổi từng ngưỡng, tối đa 3.265/446.005 nhãn đổi, khoảng 0,732%. Drain 1%→5% đổi 17,98% lớp dương. Lệnh muộn 5→10 đổi 2.786 nhãn dương, 15,34% lớp dương.
- Gap muộn 60→30 phút loại thêm 39.231 mint và không đổi nhãn trong phần giao. Đây là đổi mẫu số.
- Đối chứng riêng trên nhãn cũ trước A1 cho 363 qua exclude cũ, gồm 264 trong train/val/test dev. Không tính vào lỗi trên tập chính.
- Đây là nhãn đại diện theo quy tắc. Chưa có tỷ lệ lỗi thực tế hay bằng chứng dưới 5%. 1.000 mẫu mù chưa thẩm định, không cản việc chốt v1.0. Revision HF thực dùng chưa xác minh.

[Báo cáo audit và Sensitivity Analysis](../tools/tv3/audit/REPORT_LABEL_QUALITY_TV3.md) · [Hướng dẫn tái lập](../README.md)
