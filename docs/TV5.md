# TV5 · Metadata, kiểm tra mô hình và demo

## Phần nối vào project

1. `src/data/metadata_http.py` và `src/data/crawl_metadata.py` đọc URI khi tạo token, nhận diện CID và đường dẫn, tải JSON và trích cờ nội dung. Quy tắc thời điểm ưu tiên URI nhúng, IPFS theo CID và bản lưu hợp lệ của URL thay đổi.
2. `scripts/crawl_official_metadata.py` dùng một cache CID và đường dẫn cho dev và final. Script ghi `content_feats_<mốc>s.parquet` với khóa `mint` và bảng độ phủ theo nhóm token đủ điều kiện của TV4.
3. `scripts/run_tv5_official.py` ghép đặc trưng nền, `graph_feats` và `content_feats`, dùng vòng train GBT chung. Hai mô hình có cùng tập train và cùng tập con validation có metadata trong phép so sánh chính. Cấu hình final được đóng băng sau bước validation.
4. `scripts/analyze_tv5_report.py` kiểm tra trên toàn bộ validation, lọc riêng các cặp CID và đường dẫn chưa từng gặp trong train, thêm đối chứng URI/tên và JSON, rồi đo replay cục bộ. Phần này sử dụng dev và bảo toàn checksum của các file điểm đã công bố.
5. `scripts/compare_tv5_missing_metadata.py` thử giữ nhóm host và mẫu tên khi thiếu JSON. Bản thử giữ nguyên tham số, số vòng và seed của mô hình TV5 để đo ảnh hưởng của riêng cách xử lý dữ liệu. Đầu ra là bảng validation bổ sung.

## Đầu vào

- `data/processed/dev/` và `data/processed/final/` của bản `shared_dev_final_20261223`. Final giữ nhãn riêng cho bộ đánh giá của nhóm.
- Gói `TV4_graph_feats_SHARED_DEV_FINAL_l2_k1` cùng `MANIFEST.json`. Nếu gói nằm ở vị trí khác, truyền đường dẫn qua `--graph-root` cho crawler.
- Python và các gói trong `requirements.txt`. Quy trình TV5 đọc mã GBT và bộ đo từ checkout đang dùng. Nếu làm việc trên nhánh cũ, đặt `TV5_UPSTREAM` trỏ tới checkout mã nhóm; thư mục `data/processed/tv5_official_metadata/upstream_main` được ưu tiên khi đã có sẵn.

## Lệnh tái lập

```bash
python -m scripts.crawl_official_metadata run --scoring-only
python -m scripts.run_tv5_official preflight
python -m scripts.run_tv5_official when-ready
python -m scripts.analyze_tv5_report
python -m scripts.compare_tv5_missing_metadata
```

`when-ready` đợi hàng đợi crawl của train, validation và final kết thúc. Script ghim bộ đầu vào, lưu mô hình và dùng mô hình đã đóng băng để xuất điểm. Một lượt chạy lại với cùng đầu vào kiểm tra lại file hiện có và dùng lại điểm final đã xác minh.

| Đầu ra | Dùng trong project |
|---|---|
| `content_feats_0s.parquet`, `content_feats_30s.parquet`, `content_feats_60s.parquet`, `content_feats_300s.parquet` | Ghép với baseline và đồ thị trong từng bộ dev/final |
| `experiments/tv5_official_validation.csv` | PR-AUC hai mô hình trên cùng validation có metadata |
| `experiments/tv5_missing_metadata_validation.csv` | Đối chứng giữ URI/tên trên toàn bộ val, nhóm có JSON và nhóm thiếu JSON |
| `experiments/preds/gbt_walletprop_content_dev_<mốc>s.parquet` | Bốn file điểm validation và dev test |
| `experiments/preds/gbt_walletprop_content_final_<mốc>s.parquet` | Bốn file điểm final cùng các dòng val phục vụ chọn ngưỡng đánh giá |
| `experiments/tv5_official_results.md` | Bảng độ phủ, kết quả validation, ablation và độ trễ replay |
| `experiments/tv5_kibana_report_cases.json` | Dữ liệu 4 ca demo (`POOPINS`, `CALL`, `Marvin`, `LARP`) đã đối chiếu TV4 |
| `experiments/tv5_report_demo/tv5_kibana.ndjson` | Dashboard và panel Kibana (giao diện tiếng Anh) |
| `experiments/tv5_report_demo/tv5_kibana_bulk.ndjson` | 16 bản ghi token–mốc để nạp vào Elasticsearch |
| `experiments/tv5_kibana_demo.png` | Ảnh dashboard 4 ca để chèn vào slide dự phòng |

## Trình bày demo

Mở [Rugpull Radar · TV5](http://127.0.0.1:15601/app/dashboards#/view/rugpull-radar-tv5-replay). Giao diện gồm 4 ca thuộc tập dev test (`25–27/08/2026 UTC`): **POOPINS**, **CALL**, **Marvin** và **LARP**. Chọn **POOPINS**, chuyển từ **≤1 s** sang **30 s** để thấy danh sách ví (198 ví, có phân trang) cùng `TrustRank`, `BadRank` và `Δ risk`; bấm vào một ví để xem địa chỉ đầy đủ. Chọn **LARP** tại **60 s** hoặc **5 min** để trình bày trường hợp token đã graduate ở giây thứ 40 (`Graduated at 40s · Not scored`), vẫn hiển thị danh sách ví và cờ metadata.

Điểm rủi ro (`Risk`) là `1 −` điểm sống sót trung bình của ba seed. Cột `Δ risk (pp)` tính lại các đặc trưng đồ thị sau khi bỏ riêng ví đang xem rồi chạy lại suy luận; các đầu vào giao dịch và nội dung của GBT được giữ cố định. Dấu của `Δ risk` có thể khác dấu của `TrustRank − BadRank` vì cây dùng đồng thời nhiều đặc trưng đồ thị.

Tất cả 16 cặp token–mốc đều được đối chiếu khớp đủ 41 cột đồ thị TV4 (`max |Δ| ≤ 2.22e-16`) và khớp điểm TV5 đã khóa ở 14/14 cặp có dự đoán.

### Khởi động và nạp lại (cho mọi thành viên)

Các tệp `experiments/tv5_kibana_report_cases.json` và `experiments/tv5_report_demo/` đã có sẵn trong repo nên mọi thành viên có thể mở demo ngay mà không cần tải lại dữ liệu gốc:

```bash
docker compose -f demo/compose.kibana.yml up -d
python -m scripts.tv5_kibana_panel \
  --cases experiments/tv5_kibana_report_cases.json \
  --out experiments/tv5_report_demo --install
```

Chạy lệnh nạp sau khi `http://127.0.0.1:15601/api/status` trả về `200 OK`. Dashboard đọc index `rugpull-tv5-demo-report-cases-v1` (có thể dùng `--elastic` và `--kibana` để trỏ tới instance Elasticsearch/Kibana khác).

Khi cần dựng lại dữ liệu 4 ca từ nguồn, chạy `scripts.fetch_tv5_case_trades` và `scripts.build_tv5_report_cases build` với gói `TV4_graph_feats_SHARED_DEV_FINAL_l2_k1` (cửa sổ 7 ngày, ngưỡng hub 2.000, λ = 2, k = 1). Nguồn giao dịch dùng [Pumpfun v2, revision đã ghim](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset/tree/5e7101aa39db6d16b6f05335d1ec9e0be8d03bc4).

## Replay TV5 qua Kafka, Spark và Elasticsearch

Job `scripts/replay_tv5_speed.py` đọc các bản ghi checkpoint từ Kafka bằng Spark Structured Streaming, suy luận bằng ba mô hình TV5 đã khóa của từng mốc và ghi vào một index Elasticsearch riêng cho mỗi lượt chạy. Bản ghi có khóa `mint`, mốc 0/30/60/300 giây, thời gian checkpoint theo dữ liệu lịch sử và thời gian thực lúc gửi. Spark lấy đặc trưng nền, đồ thị và nội dung từ snapshot dev đã đóng băng. Đối chiếu chỉ dùng điểm dev chính thức theo khóa mint và mốc, kiểm tra riêng cả ba seed với ngưỡng sai lệch tuyệt đối `1e-12`.

Với Java 21, Python có `pyspark==4.1.2` và `confluent-kafka` cùng môi trường mô hình đã khóa, khởi động Kafka riêng và Elasticsearch cục bộ bằng hai file Compose trong `demo/`, rồi chạy:

```bash
docker compose -f demo/compose.tv5-speed.yml up -d
docker compose -f demo/compose.kibana.yml up -d
SPARK_LOCAL_IP=127.0.0.1 PYSPARK_SUBMIT_ARGS='--master local[2] --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.2 pyspark-shell' \
  python -m scripts.replay_tv5_speed --day 2026-08-22 --speed 3600
```

Đồng hồ bắt đầu ngay lúc producer gửi bản ghi checkpoint và dừng khi Elasticsearch trả về xác nhận bulk thành công. Tốc độ `3600×` nén thời gian giữa các checkpoint lịch sử. Phép đo bao gồm Kafka, chờ micro-batch, tra snapshot, suy luận và ghi điểm. Công việc nhận giao dịch từ Solana, dựng đặc trưng từ sự kiện thô và đợi metadata thuộc phần trước bản ghi checkpoint, ngoài phạm vi của đồng hồ này.
