# Tái lập audit TV3

Bảng tổng hợp có sẵn trong tables/. Kiểm nội dung CSV ngay từ ZIP, không cần dữ liệu. Dùng các phiên bản môi trường trong AUDIT_MANIFEST.json. Công cụ cận cần SciPy.

    $py = 'python'
    $pkg = (Resolve-Path '.').Path
    & $py -B "$pkg/tools/tv3/audit/tools/verify_summary.py"
    Push-Location "$pkg/audit/tools"
    & $py -B -m unittest -v test_finite_bounds
    Pop-Location

## Tính lại từ nguồn local đã được cấp riêng

Thiết lập TV3_PROCESSED, TV3_QUOTE_DIR và TV3_CASE_2 như [README](../../../README.md), dùng các Parquet có checksum đúng phiên bản. Đây là audit từ bản dev đã dựng, không phải bước dựng dev. Chọn TV3_AUDIT_DIR mới bên ngoài gói và dữ liệu nguồn. Công cụ tạo staging trade và DuckDB nội bộ có định danh mint và ví. Giữ staging riêng, chỉ trao đổi các CSV tổng hợp. Không dùng gói để rút lại hoặc thay mẫu mù đã khóa.

    $env:TV3_AUDIT_DIR = 'D:/runs/tv3-label-audit'
    & $py -B "$pkg/tools/tv3/audit/tools/raw_audit.py"
    & $py -B "$pkg/tools/tv3/audit/tools/aggregate_audit.py"
    & $py -B "$pkg/tools/tv3/audit/tools/source_checks.py"

Raw audit kiểm SHA-256 nguồn, tính lại đại lượng giao dịch từ 43 file trades_t4 theo C3. Aggregate audit tái tạo nhãn, exclude, kiểm lịch sử và tạo thống kê độ nhạy. Source checks tính lại gaps, đọc tóm tắt độ phủ và đối chiếu 363/264 với nhãn cũ. Phạm vi thời gian, lớp, cỡ mẫu và nguyên tắc thẩm định có ở [kế hoạch](PLAN.md) và [manifest](AUDIT_MANIFEST.json).

Sau này, người giữ mẫu chạy finite_bounds.py với --review-dir trỏ tới thư mục nội bộ đã có khóa và phiếu theo [hướng dẫn mù](BLIND_REVIEW.md), cùng --reference-validated chỉ khi chuẩn đã được xác nhận. Gói không kèm khóa, phiếu hay kết quả từng mint.
