# Rugpull Radar Graph · TV3 v1.0

Rule **TV3 v1.0** được chốt ngày 16/12/2026 cho phần dev của đồ án Web Mining. Phạm vi này dùng nhãn đại diện theo quy tắc và features tại 0/30/60/300 giây. Xem [quy tắc](docs/TV3_RULE_v1.0.md), [gaps](docs/DATA_GAPS.md), [tóm tắt](docs/TV3_TEAM_SUMMARY.md), [changelog](docs/TV3_CHANGELOG.md) và [label audit](tools/tv3/audit/REPORT_LABEL_QUALITY_TV3.md).

Dữ liệu thuộc [Slinky21/Pumpfun_v2_dataset](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset), CC-BY-4.0. Repository chỉ lưu code, công cụ và bảng tổng hợp. ZIP phát hành không gồm dữ liệu. Pilot và các ZIP dữ liệu đời trước chưa áp dụng A1 v1.0; giữ chúng riêng khỏi kết quả v1.0. Revision HF từng dùng vẫn chưa xác minh.

## Đầu vào

| Tham số | Nội dung |
|---|---|
| TV3_CODE | Thư mục gốc của bản phát hành TV3 v1.0. Nếu dùng base 736d312, áp TV3_RELEASE_v1.0.patch trước khi chạy |
| TV3_PROCESSED | creates.parquet, graduates.parquet, data_gaps.csv, trades_t4 gồm 43 file và tv3check2 gồm tokens và bốn features DEV cũ |
| TV3_QUOTE_DIR | create_cols.parquet có mint và c_vsol, cùng parts/ gồm 43 bản tổng hợp cho phép kiểm 363. Dùng bản sao vật lý lâu dài bên ngoài repo Git |
| TV3_CASE | Thư mục đích mới, riêng cho từng lượt và số luồng |
| TV3_CACHE | Tệp cache creates làm giàu reserve trong case, tạo bằng reserve_cache.py |
| TV3_CASE_2, TV3_CASE_4 | Hai case hoàn chỉnh để đối chiếu exact |
| TV3_COMPARE_DIR | Thư mục hợp lệ để ghi comparison.json và spill đối chiếu |

Cửa sổ mint dev [10/8,28/8/2026) UTC. Dùng Parquet đã xử lý, không tải HF. Mỗi lượt dựng tạo gaps mới, tokens mới, bốn features bundle ở 0/30/60/300 giây và run_state riêng. Các file tạm ở dưới case. Bản dựng chia thành 16 phần tuần tự, 4 GB. Bằng chứng đầu vào gồm đủ quote theo mint trong cửa sổ dev và schema hf_row, ts của 43 file trade. Giữ A2, A3 và khóa C3 hiện hành. A1 nghiêm ngặt là một phần của rule TV3 v1.0 đã chốt ngày 16/12/2026.

## PowerShell với checkout TV3 v1.0

Chạy từ checkout đã chứa thay đổi phát hành trên nhánh tv3-data. Dùng Python 3.12.7, DuckDB 2.0.1, PyArrow 23.0.1 và pytest 7.4.4 để tái lập môi trường đã kiểm. Chỉnh các đường dẫn mẫu tới dữ liệu local được cấp riêng.

    $clean = (Resolve-Path '.').Path
    $pkg = Join-Path $clean 'tools/tv3'
    $py = 'python'
    $env:TV3_CODE = $clean
    $env:TV3_PROCESSED = 'D:/data/tv3-processed'
    $workspace = 'D:/workspace/tv3-project'
    $env:TV3_QUOTE_DIR = Join-Path $workspace 'tv3-data-local/dev-20260810-27/zq'
    $env:TV3_CASE = 'D:/runs/tv3-dev-2'
    $env:TV3_CACHE = Join-Path $env:TV3_CASE 'reserve-cache/creates.parquet'
    $env:DUCKDB_THREADS = '2'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & $py -B "$pkg/tools/verify_inputs.py"
    & $py -B "$pkg/tools/reserve_cache.py"
    & $py -B "$pkg/tools/build_dev.py" --preflight
    & $py -B "$pkg/tools/build_dev.py"
    & $py -B "$pkg/tools/verify_dev.py"
    & $py -B "$pkg/tools/check_363.py"
    & $py -B "$pkg/tools/trace_a1.py"

Để resume một lượt gián đoạn, xác minh lại checksum, giữ nguyên code, cache, input, case và số luồng, rồi gọi lại build_dev.py. Dùng case mới nếu đổi cấu hình, dữ liệu hay phiên bản. Nếu cần bản 4 luồng, đặt TV3_CASE mới, TV3_CACHE mới và DUCKDB_THREADS=4, rồi chạy lại reserve_cache, preflight và build. Không sao chép run_state của lượt trước. Mốc bên dưới so theo mint và kiểu Parquet, dùng NULL-safe, không dùng thứ tự dòng hoặc hash file.

    $env:TV3_CASE_2 = 'D:/runs/tv3-dev-2'
    $env:TV3_CASE_4 = 'D:/runs/tv3-dev-4'
    $env:TV3_COMPARE_DIR = 'D:/runs/tv3-dev-compare'
    & $py -B "$pkg/tools/verify_outputs.py"
    & $py -B "$pkg/tools/compare_2_4.py"

## Test nghiêm ngặt

    Push-Location $env:TV3_CODE
    $env:DUCKDB_MEMORY_LIMIT = '4GB'
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    foreach ($n in 1,4) {
        $env:DUCKDB_THREADS = "$n"
        & $py -B "$pkg/tools/run_tests.py" --runxfail -p no:cacheprovider --basetemp "tv3-test-$n" tests/test_config.py tests/test_labels.py tests/test_features.py tests/test_pipeline_regression.py tests/test_trial_boundaries.py tests/test_tv3_next.py tests/test_a3_history.py
    }
    Pop-Location

## Đọc kết quả và truy vết A1

Mốc mong đợi là 710.921 mint mỗi bảng, 0 lệch exact khi đối chứng 2/4 luồng và 16.342 exclude bổ sung so với tv3check2, trong đó 327 mint không giao dịch. 363 là số mint thuộc nhóm reserve khác 30 tỷ có label 0 dù đủ ngưỡng lệnh/ví muộn và qua exclude cũ trên toàn dev. A3 giữ graduation giờ 25 trong history sau khi đã quan sát và sau giây sự kiện, với điều kiện nguồn không bị loại và sự kiện nằm trong lookback. Nhãn nguồn vẫn dùng 24 giờ.

Schema mốc giữ nguyên, chưa xuất quote_sol hay excl_reason. trace_a1.py mặc định chỉ in bảng tổng hợp theo reserve, có trade, mayhem và exclude. Chỉ đặt TV3_PRIVATE_REASON_OUT tới một tệp mới trong không gian dữ liệu riêng khi cần bảng từng mint. Giữ bảng đó ngoài zip và ngoài chat. INPUT_SHA256.json dùng cho đầu vào; gói ZIP có checksum riêng để kiểm bản bàn giao.

## Bố cục dữ liệu cấp riêng

Cấp dữ liệu cho người nhận qua kênh dữ liệu nội bộ đã được phê duyệt. ZIP này chỉ chứa công cụ, patch, tài liệu và checksum. Cấu trúc dưới đây tính từ thư mục dự án hoặc thư mục run do người nhận chọn.

- tv3-data-local/dev-20260810-27/zq/create_cols.parquet và zq/parts/ giữ đúng tên tương đối. Đây là bản sao vật lý lâu dài trên cùng máy. Có thể đặt TV3_QUOTE_DIR ở một thư mục lâu dài tương đương trên máy khác.
- TV3_PROCESSED trỏ tới data/processed của nguồn local. Cấp creates.parquet, graduates.parquet, data_gaps.csv, 43 file trades_t4 và năm bảng tv3check2 đúng checksum.
- Hai đầu ra đã kiểm ở sol-tv3-review/evidence/finish-full-dev/result (4 luồng) và sol-tv3-review/evidence/handoff-dev-2/result (2 luồng) trên Acer. Mỗi result gồm tokens.parquet và features_0s.parquet, features_30s.parquet, features_60s.parquet, features_300s.parquet. Cấp thêm data_gaps.csv ở cấp case nếu đối chiếu 2/4.
- Dùng python -B tools/tv3/tools/verify_inputs.py trước khi tạo cache hoặc resume. Công cụ kiểm bytes và SHA-256 của dữ liệu đầu vào tại các đường dẫn đã cấu hình. Quy trình TV3 v1.0 không cần thư mục tạm của công cụ khác.

## Revision Hugging Face

SOURCE_PROVENANCE.json ghi tình trạng theo nhóm. Review Lưu trữ dùng mã rút gọn 5e7101a. HF API xác nhận commit ứng viên 5e7101aa39db6d16b6f05335d1ec9e0be8d03bc4 tồn tại trong dataset Slinky21/Pumpfun_v2_dataset. Revision từng dùng trên Acer vẫn chưa xác minh. Checksum tệp đã xử lý là định danh nội dung local.

Trong một lượt riêng đã được cấp phép đọc nguồn, chốt SHA 40 ký tự qua endpoint metadata revision. Truyền cùng SHA vào list_repo_tree(..., revision=sha) và URL resolve/<sha>/, gồm cả luồng tạo bản tổng hợp quote. Dùng cache cây đặt tên theo SHA. Lưu manifest mỗi đường dẫn raw chứa revision bất biến, mã blob hoặc LFS/Xet nếu công khai, ETag và kích thước khi có, cùng dấu kiểm tạo bản xử lý. Cách này tạo bằng chứng cho lần dựng mới. Nó không gán revision ngược cho file cũ.
