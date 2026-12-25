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

## Chấm điểm theo luồng qua Kafka, Spark và Elasticsearch

`scripts/replay_stream.py` phát lại một ngày validation qua Kafka và chấm bằng mô hình chính. Mỗi lần tạo token, giao dịch và lần graduate là một tin nhắn, gửi theo đúng thứ tự đã xảy ra; sau mỗi giây có một tin báo hết giây. Cứ mỗi giây Spark lấy các tin mới, `src/stream.py` cập nhật trạng thái của các token dưới 300 giây tuổi, tính đặc trưng ở các mốc vừa kết thúc, chấm điểm rồi ghi vào Elasticsearch.

Hai phần được chuẩn bị trước ngày phát lại:

- điểm ví theo từng giờ, tính từ giao dịch trước giờ đó như trong `src/graph/propagate.py`;
- kết cục của token cũ, kèm thời điểm biết kết cục. Luồng chỉ dùng một kết cục sau thời điểm này.

Cần Java 21, `pyspark==4.1.2`, `confluent-kafka` và các gói trong `requirements.txt`.

```bash
export PROC_OUT=dev
# 1. Dữ liệu của ngày phát lại (cần data/processed/trades từ 14/8 đến 23/8; bỏ qua nếu đã có thư mục stream_2026-08-22)
python -m scripts.build_stream_inputs --day 2026-08-22
# 2. Mô hình chính và điểm batch để đối chiếu
python -m src.models.gbt --graph 1 --graph-suffix _mature_l2_exclude --name gbt_walletprop_check --tag dev
# 3. Phát lại nhanh gấp 60 lần, khoảng 25 phút
docker compose -f demo/compose.tv5-speed.yml up -d
docker compose -f demo/compose.kibana.yml up -d --wait elasticsearch
python -m scripts.replay_stream --day 2026-08-22 --model gbt_walletprop_check_dev --speed 60
```

Kết quả in ra màn hình và lưu ở `data/processed/dev/stream_2026-08-22/replay_report.json`: số điểm, số điểm trùng với batch cho cả ba seed, và thời gian ở mỗi mốc. Thời gian tính từ tin báo hết giây của mốc đến khi Elasticsearch xác nhận đã lưu điểm, nên gồm Kafka, thời gian chờ micro-batch, tính đặc trưng, chấm điểm và lưu. Thời gian để một giao dịch đi từ Solana tới Kafka không nằm trong phép đo.

### Dashboard cho token vừa lên sàn

`scripts/replay_demo.py` phát lại 5 phút đầu của một token demo qua đúng luồng trên và đưa kết quả của mọi token tạo trong 5 phút đó lên dashboard (`scripts/live_dashboard.py`):

- **Just launched**: tám token mới nhất, với rủi ro và kết luận sau giây đầu tiên.
- **Predicted to survive so far**: các token đang được đoán sống qua 24 giờ ở mốc gần nhất. Các cột 30 giây, 60 giây, 5 phút được điền khi token tới mốc. Token bị rút cạn, đã graduate hoặc bị đoán lại là không sống thì ra khỏi danh sách.
- **Wallets of one token**: các ví của token vừa bấm chọn, hoặc của token ghi trong lệnh nếu chưa bấm. Bỏ bộ lọc phía trên dashboard để quay lại.

Kết luận dựa vào ngưỡng có MCC cao nhất trên validation ở từng mốc, như trong `src/eval.py`. `Δ risk` cần chấm lại một lần cho mỗi ví nên chỉ có ở token ghi trong lệnh và các token được đoán sống. Tên token do người tạo tự đặt và có tên phản cảm, nên ngoài 4 token demo, các token khác hiện bằng phần đầu của địa chỉ.

```bash
export PROC_OUT=dev
# Dữ liệu ngày 25/8 (Marvin) và 27/8 (ba token còn lại); bỏ qua nếu đã có hai thư mục stream_2026-08-25, stream_2026-08-27
python -m scripts.build_stream_inputs --day 2026-08-25
python -m scripts.build_stream_inputs --day 2026-08-27
docker compose -f demo/compose.tv5-speed.yml up -d
docker compose -f demo/compose.kibana.yml up -d
# Tạo index và dashboard mới; lệnh tự đợi Kibana lên. Chạy lại thì xóa kết quả cũ
python -m scripts.replay_demo --install
python -m scripts.replay_demo --token POOPINS --model gbt_walletprop_check_dev --speed 5
```

Mở [Rugpull Radar · live replay](http://127.0.0.1:15601/app/dashboards#/view/rugpull-radar-live) trước khi chạy lệnh cuối. Với `--speed 5`, từ lúc token được tạo đến mốc 5 phút mất khoảng một phút, chưa kể thời gian khởi động Spark; `--speed 1` là đúng tốc độ thật. Dashboard làm mới mỗi giây. Token đã bấm chọn vẫn được giữ, còn muốn bấm chọn mốc hoặc ví thì tạm dừng tự làm mới ở góc trên bên phải.

Dashboard này chấm bằng mô hình chính nên không có dòng `GBT + graph + metadata`, và `Δ risk` khác với dashboard 4 ca ở trên, vốn tính bằng mô hình có metadata. Dashboard 4 ca vẫn giữ nguyên để dự phòng.
