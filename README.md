# CineRec — Hệ thống gợi ý phim

CineRec là đồ án môn Lập trình hướng đối tượng của nhóm **Night Owls**.
Hệ thống sử dụng điểm đánh giá phim để xếp hạng các phim người dùng chưa chấm,
đồng thời cung cấp quy trình đánh giá các thuật toán trên cùng dữ liệu.

Phase 2 phát triển từ bản phase 1 của nhóm trên `main`: giữ Popularity và ItemKNN
làm baseline, bổ sung Matrix Factorization, tiếp nhận rating mới và đánh giá
khả năng gợi ý khi người dùng có ít lịch sử.

[Cài đặt và chạy](#cài-đặt-và-chạy) · [Kiến trúc](#kiến-trúc) ·
[Phát triển cùng nhóm](#phát-triển-cùng-nhóm) · [Tài liệu](#tài-liệu)

## Chức năng và tiến độ

### Đã triển khai ở phase 1

- Đọc và kiểm tra dữ liệu MovieLens `ml-latest-small`.
- Chia train/validation/test theo từng user, mặc định 80/10/10 với seed 42.
- **Popularity:** xếp hạng phim theo số lượt đánh giá từ 4 sao trở lên trong train.
- **ItemKNN:** tìm các phim có mẫu rating tương tự, rồi dùng lịch sử của user
  để ước tính điểm cho phim chưa chấm bằng trung bình có trọng số.
- Trả tối đa K phim chưa được user chấm trong train; điểm cao đứng trước,
  hòa điểm thì ưu tiên ID nhỏ hơn.
- Đánh giá bằng Recall@K, NDCG@K, Precision@K và MAP@K; có adapter đối chứng Cornac.
- Kiểm thử các layer và chạy gợi ý qua CLI.

### Phạm vi phát triển phase 2

| Hạng mục | Mục đích | Trạng thái |
| --- | --- | --- |
| MovieLens 1M | Thực nghiệm trên bộ rating lớn hơn, thêm loader `.dat` | Đã tích hợp loader của Khoa; MF/Streamlit đã smoke trên 1M, chưa tune |
| Metadata thể loại và split mới | Đo độ đa dạng; hỗ trợ temporal/global ratio split | Đã triển khai MovieMetadata, load_movie_metadata(), RatioSplitter, GlobalTemporalSplitter, SplitterFactory và kiểm thử |
| Matrix Factorization (MF) | Học vector user/phim từ rating để dự đoán điểm | Đã có implementation và test MF |
| Profile scoring và MF fold-in | Dùng rating vừa nhập để tạo gợi ý, giữ model cộng đồng cố định | MF, Popularity và ItemKNN đã có profile API; ItemKNN có neighbor chỉ đọc |
| Hỏi đáp sở thích | Nhận thêm rating của user ít lịch sử; cho phép bỏ qua hoặc dừng | Demo local có bổ sung rating cho cả 3 model; chưa có hỏi thích nghi |
| Lưu/tải model và fallback | Tái sử dụng model đã train; bù phim phổ biến khi thiếu kết quả | Đã triển khai `model_store.py`, tối ưu Top-K `heapq.nlargest`, `fallback_model`/`recommend_hybrid` và 5 subcommand CLI kèm tests |
| Đánh giá mở rộng | Đo coverage, quality retention, độ đa dạng và tác động của thiếu lịch sử | Đã có đặc tả |

Tiến độ chi tiết ở [TODO](TODO.md). Chữ ký hàm và skeleton chưa được tính là
implementation hoàn chỉnh. Các API bổ sung đang được review tại
[hợp đồng phase 2](docs/phase2/API.md).

## Kiến trúc

CineRec tổ chức thành bốn layer với các đối tượng dữ liệu chung:

```text
MovieLens
   │
   ▼
Data Layer ─────► InteractionDataset / DatasetSplits
   │                     │
   │ train               │ held-out ratings
   ▼                     ▼
Model Layer         Evaluation Layer
   │ score               ▲
   ▼                     │ ranking
Service Layer ────────────┘
   │
   ▼
CLI / điểm vào ứng dụng
```

- **Data** chịu trách nhiệm đọc, kiểm tra, chia dữ liệu và cung cấp metadata.
- **Models** học từ train và tính điểm; không đọc nhãn test.
- **Services** chọn ứng viên, gọi model, xếp Top-K và điều phối phản hồi người dùng.
- **Evaluation** giữ bài kiểm tra, gọi luồng xếp hạng và tổng hợp các chỉ số.

Luồng gợi ý hiện có nhận `user_id` và `top_k`, sử dụng lịch sử rating trong train.
Luồng profile đang phát triển sẽ nhận rating mới, chuẩn bị profile một lần,
chấm các phim ứng viên và dùng Popularity bù khi chính sách cho phép.

Với MF, **fold-in** giữ nguyên vector phim đã học và học vector user từ những
rating vừa nhận. Nó thuộc phần triển khai phase 2, chưa có trong CLI hiện tại.

## Cài đặt và chạy

Yêu cầu **Python 3.10+**. Chạy các lệnh sau tại thư mục gốc repository.

### 1. Tạo môi trường và cài package

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Các ví dụ dùng Python trong môi trường ảo trên Windows. Trên Linux/macOS,
thay bằng Python của môi trường tương ứng.

### 2. Chuẩn bị dữ liệu

Tải và giải nén `ml-latest-small`, rồi đặt các file như sau:

```text
data/
  ml-latest-small/
    movies.csv
    ratings.csv
```

Dataset được tải riêng, không nằm trong repository. Có thể truyền đường dẫn
thư mục dataset khác qua `--data-dir`. Xem [thông tin dữ liệu](docs/dataset_choice.md).
Bộ `ml-1m` đặt tại `data/ml-1m/` (`movies.dat`, `ratings.dat`) và đã được hỗ trợ qua `MovieLens1MRepository` hoặc `create_repository(data_dir)` (tự nhận diện CSV/DAT).

### 3. Chạy gợi ý

Các lệnh dưới đây sử dụng chức năng phase 1 đã triển khai:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model popularity
.\.venv\Scripts\python.exe main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model item_knn --num-neighbors 20
```

CLI đã hoàn thiện 5 subcommand cho Service Layer (cú pháp phase 1 không có subcommand tự động chạy `recommend`):

- `fit`: huấn luyện model trên `splits.train` và lưu `ModelArtifact` (`--save-model`).
- `recommend`: gợi ý cho 1 hoặc nhiều user (`--user-id` / `--user-ids`), hỗ trợ nạp model đã lưu (`--load-model`, hoạt động dù có truyền `--data-dir` hay không), bù cold-start (`--fallback-model` / `--fallback-load-model`) và xuất `--format table|json|csv`.
- `evaluate`: đánh giá model với đủ 4 metrics trên `--split validation|test` (tùy chọn lưu `--output`).
- `tune`: quét `--neighbors-grid` cho ItemKNN chỉ trên `splits.validation` để tránh leakage (chỉ đánh giá trên `test` khi bật `--eval-test`).
- `compare`: so sánh các model theo Top-K cho một `--user-id` hoặc theo 4 metrics trên `validation`/`test`.

```powershell
.\.venv\Scripts\python.exe main.py fit --data-dir data/ml-latest-small --model item_knn --num-neighbors 20 --save-model experiments/item_knn_k20.pkl
.\.venv\Scripts\python.exe main.py fit --data-dir data/ml-latest-small --model mf --num-factors 32 --num-epochs 20 --save-model experiments/mf.pkl
.\.venv\Scripts\python.exe main.py recommend --load-model experiments/item_knn_k20.pkl --user-ids 1 2 --top-k 10 --format json
.\.venv\Scripts\python.exe main.py evaluate --data-dir data/ml-latest-small --model mf --split validation --top-k 10
.\.venv\Scripts\python.exe main.py tune --data-dir data/ml-latest-small --neighbors-grid 5 10 20 50 --metric ndcg_at_k --eval-test
.\.venv\Scripts\python.exe main.py compare --data-dir data/ml-latest-small --models popularity item_knn mf --split validation --top-k 10
```

`top_k` là số kết quả tối đa; `num_neighbors` là số láng giềng mỗi phim giữ khi
fit ItemKNN. Hai tham số có ý nghĩa riêng. ItemKNN có thể trả ít hơn K phim nếu
không đủ cơ sở tính điểm; luồng phase 1 giữ mặc định không fallback (có thể bật
qua `--fallback-model popularity` khi gọi `recommend`).

Luồng hỏi đáp trên CLI sẽ có hướng dẫn chạy khi tích hợp và kiểm thử hoàn tất; không dùng
skeleton để báo kết quả thực nghiệm.

### 4. Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Khi thử trên baseline trước tích hợp phase 2, bộ test có 96 test và đạt `OK`
ngày 04/12/2026. Sau mỗi thay đổi cần chạy lại và ghi kết quả thực tế; mốc này
không xác nhận các tính năng mới đã được kiểm thử.

### 5. Đối chứng Cornac (tùy chọn)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[benchmark]"
.\.venv\Scripts\python.exe benchmarks/cornac_benchmark.py --data-dir data/ml-latest-small --top-k 10 --output experiments/results.json
```

Cornac nằm ở phần benchmark, không được nhập vào các model tự viết.

## Đánh giá mô hình

Model chỉ học từ **train**. **Validation** dùng để chọn cấu hình, **test** dùng
để báo cáo cuối. Các model được so sánh bằng cùng protocol và tập ứng viên.

Phase 2 bổ sung ba góc nhìn bên cạnh các metric ranking hiện có:

- **Service Coverage@K:** tỷ lệ user đủ điều kiện nhận đủ K phim.
- **Quality Retention:** chất lượng giữ lại khi giảm lịch sử so với full-history
  của cùng model và cùng chính sách phục vụ.
- **ILD@K:** mức khác nhau về thể loại trong một danh sách gợi ý.

Trong thí nghiệm profile, các user mục tiêu được loại khỏi dữ liệu học cộng đồng
trước khi fit. Model chỉ nhận phần rating được tiết lộ. Tập user, candidates và
nhãn kiểm tra được chốt trước khi so sánh các mức lịch sử.

Coverage cao không tự chứng minh cá nhân hóa tốt; danh sách đa dạng cũng cần
đọc cùng độ phù hợp. Báo cáo phải nêu số user, trường hợp không tính được và
số phim được bù bằng Popularity. Xem [quy tắc tích hợp](docs/phase2/API.md).

## Cấu trúc repository

```text
main.py                     CLI hiện có
src/cinerec/
  entities/                 User, Movie, Interaction, Recommendation, MovieMetadata
  data/                     Dataset, loader và các cách chia tập
  models/                   Base, Popularity, ItemKNN; MF/fold-in và profile contracts
  services/                 Chọn ứng viên và xếp hạng
  evaluation/               Metrics và evaluator
tests/                      Kiểm thử đơn vị và tích hợp
benchmarks/                 Adapter và đối chứng thư viện
experiments/                Cấu hình, kết quả và ghi chú thực nghiệm
contracts/phase2/           Chữ ký .pyi để review, không phải module runtime
docs/phase2/                API, phân công và hướng dẫn tích hợp mới
docs/                       Tài liệu kiến trúc và hợp đồng phase 1
TODO.md                     Checklist công việc phase 2
```

## Phát triển cùng nhóm

| Thành viên | Phụ trách |
| --- | --- |
| Trần Đình Khoa — A | Data Layer, entities và metadata |
| Lê Trịnh Duy Bình — B | Model Layer, MF/fold-in và profile scoring |
| Bùi Thiện Nhân — C | Metrics, evaluation và thực nghiệm |
| Nguyễn Hoàng Thái — D | Service, CLI/demo và tích hợp |

`phase-2` là nhánh tích hợp phần mở rộng. Mỗi người nên tạo nhánh riêng từ
`origin/phase-2`, rồi mở pull request về `phase-2`. Ví dụ cho phần model:

```powershell
git fetch origin
git switch -c feature/phase2-models origin/phase-2
```

Trước khi đổi API, trao đổi với người gọi hàm và cập nhật contract, code,
test trong cùng PR. Giữ đường chạy cũ để kiểm tra regression. Dataset,
model artifact, môi trường ảo và kết quả lớn không đưa lên Git.

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| [Bắt đầu phase 2](docs/phase2/README.md) | Phạm vi và thứ tự đọc |
| [API phase 2](docs/phase2/API.md) | Chữ ký, đầu vào/đầu ra, lỗi và invariants |
| [Phân công phase 2](docs/phase2/TASKS.md) | File phụ trách, dependency và bàn giao |
| [Hướng dẫn tích hợp](docs/phase2/INTEGRATION.md) | Luồng gọi, prepared profile và Git workflow |
| [Quyết định cần review](docs/phase2/DECISIONS.md) | Điểm đã thống nhất và nội dung còn chờ xác nhận |
| [Checklist](TODO.md) | Tiến độ theo từng phần |
| [API phase 1](docs/module_contracts.md) | Hợp đồng cũ tiếp tục được sử dụng |
| [Kiến trúc và UML](docs/architecture.md) | Thiết kế các layer |
| [Dataset](docs/dataset_choice.md) | Nguồn và quy ước dữ liệu |
| [Kiểm tra tích hợp](docs/integration_check.md) | Kết quả kiểm tra và giới hạn của baseline |
| [Quy ước phát triển](docs/coding_conventions.md) | Code style và quy trình làm việc |

Thư viện đối chứng: [Cornac](https://github.com/PreferredAI/cornac).
