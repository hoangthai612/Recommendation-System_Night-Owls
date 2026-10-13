# CineRec — API chung giữa các module

Nhóm đã thống nhất API và các quy tắc dưới đây để A, B, C, D làm độc lập. Nếu muốn đổi tên hàm, tham số, kiểu trả về, cách tính metric hoặc quy tắc lọc ứng viên, hãy cập nhật code, docs và tests trong cùng PR để các phần liên quan review. Mã hiện tại vẫn là bộ khung: `Popularity`, `ItemKNN`, metrics, evaluator, loader, splitter, CLI và Cornac chưa được hiện thực.

## Quyết định đã chốt

| Vấn đề | Trạng thái | Quy tắc áp dụng |
|---|---|---|
| Tên class, kiểu dữ liệu và public API ở các bảng dưới | **ĐÃ CHỐT** | Giữ `item_id`, `num_neighbors`, `top_k` cùng tên hàm, tham số và kiểu trả về của `fit/score/compute/evaluate/recommend`. |
| Ứng viên = item có interaction trong train và user chưa tương tác trong train | **ĐÃ CHỐT** | Service đã hiện thực; model tự viết và adapter Cornac dùng cùng Service và metrics. |
| Tỷ lệ train/validation/test **80/10/10** | **ĐÃ CHỐT** | Mặc định `validation_fraction=0.1`, `test_fraction=0.1`; splitter vẫn là phần A cần hiện thực. |
| Split theo từng user với `random_seed=42` | **ĐÃ CHỐT** | Xáo trộn và làm tròn theo quy tắc cụ thể bên dưới. |
| Benchmark chính chỉ xét user có lịch sử train và relevant item hợp lệ trong test | **ĐÃ CHỐT** | Evaluator và Cornac áp dụng cùng một điều kiện; báo số trường hợp bị loại. |

## 1. Kiểu dữ liệu và bất biến

| Kiểu | Thuộc tính public | Quy tắc |
|---|---|---|
| `User` | `user_id: int` | ID dương, giữ nguyên ID MovieLens; không ánh xạ toàn cục. |
| `Movie` | `item_id: int`, `title: str` | ID dương, tiêu đề không rỗng. |
| `Interaction` | `user_id: int`, `item_id: int`, `rating: float`, `timestamp: int \| None` | Rating dương, hữu hạn. Một cặp user–movie chỉ xuất hiện một lần trong mỗi dataset. |
| `InteractionDataset` | `users: tuple[User, ...]`, `movies: tuple[Movie, ...]`, `interactions: tuple[Interaction, ...]` | Catalog user/movie chung cho các split, không chứa thống kê rating; mọi interaction tham chiếu ID hợp lệ. Dữ liệu chỉ đọc sau khi tạo. |
| `DatasetSplits` | `train`, `validation`, `test: InteractionDataset` | Catalog giống nhau; ba tập cặp `(user_id, item_id)` không giao nhau. |
| `Recommendation` | `movie: Movie`, `ranking_score: float` | Điểm hữu hạn, chỉ có ý nghĩa thứ tự trong **cùng một model**. |

`MovieLensRepository` đọc `ratings.csv` (`userId,movieId,rating,timestamp`) và `movies.csv` (`movieId,title,genres`) từ thư mục MovieLens `ml-latest-small`. File thiếu, header/dòng sai định dạng, ID ngoài catalog và cặp lặp phải báo `InvalidDataError` (có thể giữ nguyên `OSError` cho lỗi quyền đọc). Không tự tải dữ liệu. Chuyển `userId -> user_id`, `movieId -> item_id`; giữ rating gốc 0.5–5.0 và timestamp Unix giây dưới dạng `int`. CSV là UTF-8 và tiêu đề có thể chứa dấu phẩy trong dấu ngoặc kép: dùng `csv.DictReader`, không `str.split(",")`. `genres`, `tags.csv`, `links.csv` chưa cần cho hai model collaborative filtering. Catalog lấy toàn bộ phim từ `movies.csv`; user lấy từ `ratings.csv`. Xem [dataset_choice.md](dataset_choice.md).

### API của Data Layer (A)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `DataRepository` | `load(self) -> InteractionDataset` | Trừu tượng. |
| `MovieLensRepository` | `__init__(self, data_dir: Path) -> None` | Thư mục chứa `ratings.csv` và `movies.csv` của `ml-latest-small`. |
| `MovieLensRepository` | `load(self) -> InteractionDataset` | Toàn bộ dữ liệu chưa chia; `InvalidDataError` nếu dữ liệu sai. |
| `InteractionDataset` | `with_interactions(self, interactions: tuple[Interaction, ...]) -> InteractionDataset` | Tạo partition mới với catalog cũ. |
| `split_interactions` | `(dataset: InteractionDataset, *, validation_fraction: float = 0.1, test_fraction: float = 0.1, random_seed: int = 42) -> DatasetSplits` | Mặc định 80/10/10 đã chốt; `InvalidRequestError` với tỉ lệ/seed sai; `InvalidDataError` khi không thể chia hợp lệ. |

Quy tắc split đã chốt: mặc định **train/validation/test 80/10/10**. A duyệt user theo `user_id` tăng dần; với mỗi user, sắp interaction theo `item_id` rồi xáo trộn bằng cùng một bộ `random.Random(random_seed)` khởi tạo một lần trước vòng lặp. Nếu user có `n` interaction, lấy `floor(n * validation_fraction)` interaction đầu cho validation, `floor(n * test_fraction)` interaction tiếp theo cho test và phần còn lại cho train. User có ít interaction có thể không có validation/test; không chuyển rating của user khác để bù tỷ lệ. Tỷ lệ 80/10/10 là mục tiêu mặc định, số lượng thực tế toàn tập có thể lệch do làm tròn. Fraction phải là số hữu hạn, không âm và tổng hai fraction nhỏ hơn 1; seed phải là `int` (không nhận `bool`). Dataset rỗng hoặc trường hợp một user không còn interaction train báo `InvalidDataError`. A ghi thuật toán và kiểm tra deterministic bằng tests.

Các bất biến bắt buộc: không để cùng cặp ở nhiều tập; mỗi user có holdout phải còn ít nhất một tương tác train; cùng một kết quả split phải được tái sử dụng cho model tự viết và Cornac. Tập test và validation không được dùng để tính popularity, độ tương tự, chuẩn hóa rating, hyperparameter cuối cùng hoặc danh sách phim đã xem. Catalog ID và tiêu đề có thể chung giữa split vì không chứa tín hiệu rating. Không trộn chính sách split ngẫu nhiên và theo thời gian trong cùng bảng kết quả.

`movies.csv` có thể chứa phim chưa có rating. **Tập ứng viên Top-K đã chốt là phim có ít nhất một interaction trong train và user đang xét chưa tương tác trong train.** Đây là tập ứng viên trước khi gọi `score()`; item được model trả `-inf` vẫn thuộc tập ứng viên nhưng không xuất hiện trong ranking. Phim relevant ở test nhưng không có interaction train là cold item ngoài tập ứng viên; Evaluator loại chúng khỏi `relevant_items`, báo cáo số phim bị loại và số user còn hợp lệ trong báo cáo thực nghiệm, ngoài giá trị metric của API. Không được âm thầm tính chúng như hit hay thay đổi tập ứng viên riêng cho từng model. **Test chỉ cung cấp nhãn sau khi đã tạo ranking**, không cấp dữ liệu để fit, tune hoặc tính score.

### API của Model Layer (B)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `BaseRecommender` | `fit(self, train_data: InteractionDataset) -> None` | Huấn luyện chỉ trên train. Dataset rỗng/sai kiểu: `InvalidDataError`; lỗi trong `_fit_impl` được truyền lên và model ở trạng thái chưa fit. |
| `BaseRecommender` | `score(self, user_id: int, item_id: int) -> float` | Điểm **xếp hạng**, cao hơn tốt hơn; `-inf` nghĩa là không xếp hạng được. Chưa fit: `ModelNotFittedError`; ID lạ: `UnknownUserError`/`UnknownItemError`; NaN/+inf: `InvalidDataError`. |
| `BaseRecommender` | `is_fitted: bool`, `training_data: InteractionDataset` | `training_data` chỉ có sau `fit` thành công. |
| `BaseRecommender` | `_fit_impl(self, train_data: InteractionDataset) -> None`, `_score_impl(self, user_id: int, item_id: int) -> float` | Hai hook trừu tượng để B hiện thực thuật toán, không bỏ qua kiểm tra đầu vào chung. |
| `PopularityRecommender` | `__init__()`, hai hook trên | B chọn công thức popularity từ **train** và ghi rõ trong báo cáo. |
| `ItemKNNRecommender` | `__init__(self, *, num_neighbors: int = 20) -> None`, hai hook trên | `num_neighbors > 0`; sai: `InvalidRequestError`. B tự chuyển `InteractionDataset` sang ma trận nội bộ và tính similarity. |

`num_neighbors` là số láng giềng của ItemKNN; `top_k` ở service/evaluator là số kết quả. Không dùng một biến `k` cho cả hai. `score` không cam kết dự đoán rating 1–5 và không cần cùng thang giữa các model. Model phải định nghĩa điểm cho user có trong catalog nhưng không có lịch sử train (ví dụ fallback popularity) hoặc trả `-inf`; chính sách thực tế phải ghi trong báo cáo. Unknown user **không** được coi là user mới. B chọn công thức similarity, trọng số rating và cách tuning khi hiện thực ItemKNN; các lựa chọn đó không làm đổi API chung. B không được dùng Cornac trong `src/cinerec/models/`.

`Popularity` và `ItemKNN` là hai model tự viết chính. Matrix Factorization chỉ là phần mở rộng sau khi hai model này có tests và kết quả đánh giá; nếu thêm, lớp mới phải tuân thủ cùng `BaseRecommender.fit/score` và đi qua cùng Service/Evaluator.

### API của Service Layer (D)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `RecommendationService` | `__init__(self, models: Mapping[str, BaseRecommender]) -> None` | Tên model không rỗng; registry sao chép vào trong. Sai: `InvalidRequestError`. |
| `RecommendationService` | `recommend(self, user_id: int, top_k: int, model_name: str) -> list[Recommendation]` | Chỉ phim **có rating trong train nhưng user chưa có interaction trong train**, giảm dần theo điểm; hòa điểm thì `item_id` tăng. Số kết quả có thể ít hơn `top_k`. |

Service sở hữu quy tắc ứng viên/lọc đã xem, chọn model, ghép metadata phim và sắp thứ tự. Không tự tính điểm thuật toán. Lỗi: `InvalidRequestError` với ID/top_k sai; `UnknownModelError` với tên lạ; `ModelNotFittedError` nếu model chưa fit; `UnknownUserError` với user không trong catalog. `-inf` bị bỏ qua. `main.py` chỉ là CLI mỏng gọi loader, split, fit rồi service. Chưa có CLI hoạt động trong bộ khung.

### API của Evaluation Layer (C)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `RankingMetric` | `name: str`, `compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float` | Trừu tượng; kết quả từ 0 đến 1. |
| `RecallAtK` | `name == "recall_at_k"`; `compute(...) -> float` | `hits@K / len(relevant_items)`. |
| `NDCGAtK` | `name == "ndcg_at_k"`; `compute(...) -> float` | Binary DCG@K / IDCG@K; `DCG = Σ rel_i / log2(i+1)`, vị trí `i` bắt đầu từ 1. |
| `Evaluator` | `__init__(self, *, relevance_threshold: float = 4.0) -> None` | Rating test `>= threshold` là relevant. |
| `Evaluator` | `evaluate(self, model: BaseRecommender, test_data: InteractionDataset, metrics: Sequence[RankingMetric], *, top_k: int) -> dict[str, float]` | Trung bình macro theo user có lịch sử train và ít nhất một relevant item hợp lệ trong test; key là `metric.name`. |

C cần kiểm tra `top_k > 0`, metrics không rỗng và tên không trùng, model đã fit, catalog test khớp train; báo lỗi nếu không có user relevant trong tập ứng viên. Benchmark chính chỉ lấy user có **ít nhất một interaction train**. Với mỗi user đó, relevant positives là rating `>= relevance_threshold` trong **test** và item thuộc tập ứng viên của Service trước khi gọi `score()`; user không còn relevant eligible bị bỏ khỏi mẫu số macro. Chỉ lấy `test_data` để xây nhãn relevant sau khi danh sách gợi ý đã được tạo. Gọi `RecommendationService.recommend()` để bảo đảm cùng tập ứng viên, bộ lọc train seen và cách phá hòa điểm. `ranked_items` là ID theo thứ tự; không có item lặp. Nếu `relevant_items` rỗng, metric không tự chia cho 0. `top_k` có thể lớn hơn số ứng viên. `dict[str, float]` chỉ chứa metric. Báo cáo thực nghiệm ghi riêng số user test, số user không có lịch sử train, số user không có relevant eligible, số user được tính metric và số cặp user–item positive bị loại vì item không có interaction train; không thêm các số đếm này vào API.

### Cornac benchmark (C)

`benchmarks/cornac_benchmark.py` chỉ là chương trình đối chứng ngoài package model. Train Cornac trên **đúng train**, chọn cấu hình trên **đúng validation**, báo cáo cuối trên **đúng test**. Cùng catalog, ứng viên train-supported, lọc train seen, nhãn rating `>= 4`, `top_k`, user đủ điều kiện và công thức metric; nếu Cornac có cơ chế đánh giá mặc định khác thì không dùng kết quả đó để so sánh trực tiếp. Ghi phiên bản Cornac, seed, cấu hình, số user, số ứng viên và số cold item loại khỏi test. Không chỉnh sửa Cornac.

C phải bọc model Cornac bằng adapter ở `benchmarks/` theo `BaseRecommender.fit/score`, rồi truyền qua **cùng `Evaluator` → `RecommendationService` → `RankingMetric.compute`** như model tự viết. Adapter chỉ chuyển ID và gọi API chấm điểm của Cornac; không đọc nhãn test để tạo điểm. Nó không nằm trong `src/cinerec/models/` và không thay thế model tự viết. Chưa có adapter trong bộ khung nên đây là hướng dẫn triển khai cho C, chưa phải tính năng đã kiểm chứng end-to-end.

## 2. Ngoại lệ và quy tắc chung

| Ngoại lệ | Khi nào |
|---|---|
| `InvalidDataError` | Entity/dataset không hợp lệ, file dữ liệu sai, score NaN hoặc +inf. |
| `InvalidRequestError` | `top_k`, `num_neighbors`, tỉ lệ split, threshold, tên metric hoặc cấu hình yêu cầu sai. |
| `UnknownUserError`, `UnknownItemError` | ID không nằm trong catalog đã load. |
| `UnknownModelError` | Model name không có trong service. |
| `ModelNotFittedError` | Dùng model trước `fit` thành công. |
| `NotImplementedError` | Chức năng phân công chưa được hiện thực trong bộ khung. Không che lỗi này bằng kết quả giả. |

Tên class dùng PascalCase; method/biến dùng snake_case. Chỉ dùng `user_id`, `item_id`, `rating`, `ranking_score`, `similarity_score`, `num_neighbors`, `top_k`. Không expose ma trận thưa của ItemKNN sang các layer khác. Với `ml-latest-small`, chạy Python 3.10+; phần lõi không cần dependency ngoài chuẩn Python. Các tập MovieLens lớn hơn có thể cùng schema CSV nhưng **không** bảo đảm cùng hiệu năng/bộ nhớ với cấu trúc object hiện tại.

## 3. Ví dụ phối hợp không cần thuật toán thật

Các test dùng một `FixedRecommender(BaseRecommender)` có `_fit_impl` rỗng và `_score_impl` trả điểm cố định, nhằm kiểm tra lifecycle và service. Fake này chỉ sống trong `tests/`, không được dùng để báo cáo kết quả thuật toán.

