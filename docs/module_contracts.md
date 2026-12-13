# CineRec — API chung giữa các module

> Hợp đồng phase 1 bên dưới được giữ nguyên. Phần bổ sung đang review ở [API phase 2](phase2/API.md); không thay các chữ ký cũ khi chưa có PR và tests.

Nhóm đã thống nhất API và các quy tắc dưới đây để A, B, C, D làm độc lập. Nếu muốn đổi tên hàm, tham số, kiểu trả về, cách tính metric hoặc quy tắc lọc ứng viên, hãy cập nhật code, docs và tests trong cùng PR để các phần liên quan review. Phần Models đã có `BaseRecommender`, `Popularity` và `ItemKNN`; các phần Data, Evaluation và CLI tiếp tục do A/C/D phụ trách.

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
| `BaseRecommender` | `fit(self, train_data: InteractionDataset) -> None` | Huấn luyện chỉ trên train. Dataset rỗng/sai kiểu: `InvalidDataError`; lỗi trong `_fit_impl` hoặc `_train` được truyền lên và model ở trạng thái chưa fit. |
| `BaseRecommender` | `score(self, user_id: int, item_id: int) -> float` | Điểm **xếp hạng**, cao hơn tốt hơn; `-inf` nghĩa là không xếp hạng được. Chưa fit: `ModelNotFittedError`; ID lạ: `UnknownUserError`/`UnknownItemError`; NaN/+inf: `InvalidDataError`. |
| `BaseRecommender` | `is_fitted: bool`, `training_data: InteractionDataset` | `training_data` chỉ có sau `fit` thành công. |
| `BaseRecommender` | `_fit_impl(self, train_data: InteractionDataset) -> None`, `_score_impl(self, user_id: int, item_id: int) -> float` | Giữ tên hook cũ cho adapter và model giả của C/D. Mặc định chuyển tiếp sang `_train` và `_get_score`. |
| `BaseRecommender` | `_train(self, train_data: InteractionDataset) -> None`, `_get_score(self, user_id: int, item_id: int) -> float` | Tên dễ đọc dùng trong hai model B; Base báo `NotImplementedError` nếu chưa viết hook nào tương ứng. Không dùng `ABC`; giữ kiểm tra đầu vào chung qua `fit/score`. |
| `PopularityRecommender` | `__init__()`, hai hook trên | Đếm rating `>= 4.0` chỉ từ **train**; công thức và cold-start ở phần dưới. |
| `ItemKNNRecommender` | `__init__(self, *, num_neighbors: int = 20) -> None`, hai hook trên | `num_neighbors` là `int` dương, không nhận `bool`; sai: `InvalidRequestError`. Tự lưu rating thưa và tính cosine, không dùng ma trận similarity dày. |

`num_neighbors` là số láng giềng của ItemKNN; `top_k` ở service/evaluator là số kết quả. Không dùng một biến `k` cho cả hai. `score` không cam kết dự đoán rating 1–5 và không cần cùng thang giữa các model. Model phải định nghĩa điểm cho user có trong catalog nhưng không có lịch sử train (ví dụ fallback popularity) hoặc trả `-inf`; chính sách thực tế phải ghi trong báo cáo. Unknown user **không** được coi là user mới. B chọn công thức similarity, trọng số rating và cách tuning khi hiện thực ItemKNN; các lựa chọn đó không làm đổi API chung. B không được dùng Cornac trong `src/cinerec/models/`.

Phase 1 có Popularity và ItemKNN. Phase 2 đã thêm MatrixFactorizationRecommender
với cùng lifecycle `BaseRecommender.fit/score`; ba model dùng chung Service/Evaluator.
MF đã có fold-in; profile API cho cả ba model được mô tả ở phần bổ sung dưới đây.

#### Cách hiện thực Models của B

**Base:** class thông thường, không dùng `ABC` hoặc decorator. `is_fitted`
và `training_data` giữ cách đọc thuộc tính bằng `property()`, không thêm
dấu `()` khi gọi từ Service. Mỗi lần gọi `fit()` xóa trạng thái cũ trước
khi kiểm tra dữ liệu; nếu lần học mới thất bại, `is_fitted` là `False`,
đọc `training_data` hoặc gọi `score()` báo `ModelNotFittedError`.
`score()` luôn trả `float`; không nhận `bool`, chuỗi, NaN hoặc `+inf`.

`fit()` gọi `_fit_impl()`, mặc định chuyển tiếp sang `_train()`.
`score()` gọi `_score_impl()`, mặc định chuyển tiếp sang `_get_score()`.
Popularity và ItemKNN giữ cách viết thuật toán bằng hai tên dễ đọc;
adapter hoặc test dùng hook cũ vẫn chạy. Nếu model viết lại cả tên cũ
và tên mới, hook tên cũ được gọi trước; Base không tự gọi hai lần.

**Popularity:** điểm là số lượt rating train `>= 4.0` của phim. Phim đã
có rating train nhưng không có rating tốt nhận `0.0`; phim có trong
catalog nhưng chưa xuất hiện trong train nhận `-inf`. User có trong
catalog nhưng chưa có lịch sử vẫn nhận điểm Popularity chung.

**ItemKNN:** lưu hai dictionary user → rating theo phim và phim → rating
theo user. Dùng ID MovieLens làm khóa, không cần index liên tục hay ma
trận đầy đủ. Cosine dùng rating gốc, không trừ trung bình; rating thiếu
được hiểu là `0` trong công thức nhưng không được lưu vào dictionary:

```text
norm(i) = sqrt(sum_u rating(u, i)^2)
sim(i, j) = sum_u rating(u, i) * rating(u, j) / (norm(i) * norm(j))
```

Norm dùng toàn bộ rating train của mỗi phim; tích vô hướng chỉ có đóng
góp từ user đánh giá cả hai phim. Với mỗi phim, giữ tối đa `num_neighbors`
phim khác có similarity dương cao nhất. Hòa similarity thì chọn `item_id`
nhỏ hơn. Đây là láng giềng **toàn cục được chọn khi fit**, trước khi xét
lịch sử riêng của từng user. Đổi `num_neighbors` cần gọi `fit()` lại.

Gọi `N(i)` là láng giềng đã giữ của phim `i`, `H(u)` là phim user `u`
đã đánh giá trong train. Điểm chỉ dùng giao của hai tập:

```text
score(u, i) = sum_j sim(i, j) * rating(u, j) / sum_j sim(i, j)
             với j thuộc N(i) và H(u)
```

Không có lịch sử train, phim chưa có rating train hoặc không có láng
giềng phù hợp trong lịch sử user: ItemKNN trả `-inf`, không fallback.
Vì vậy Service có thể trả ít kết quả hoặc không có kết quả. ID ngoài
catalog vẫn báo lỗi ở Base, không được xem là cold-start.

**Ví dụ tính tay trong test:** user 1 đánh giá phim 10 là `5`, phim 20
là `1`; user 2 đánh giá phim 10 và 30 cùng là `4`; user 3 đánh giá phim
20 là `3`, phim 30 là `4`. Khi đó:

```text
sim(30, 10) = 16 / sqrt(32 * 41)
sim(30, 20) = 12 / sqrt(32 * 10)

num_neighbors = 2:
score(1, 30) = (sim(30, 10) * 5 + sim(30, 20) * 1)
               / (sim(30, 10) + sim(30, 20))

num_neighbors = 1:
phim 20 giống phim 30 hơn, nên score(1, 30) = 1
```

**Bộ nhớ:** ItemKNN chỉ giữ tối đa `số phim train * num_neighbors` cạnh
láng giềng cùng các rating thưa. Rating được chia norm một lần rồi
lưu vào danh sách theo user, sắp tăng dần theo `item_id`. Model lưu
vị trí từng phim trong danh sách đó, rồi chỉ duyệt phần nằm sau phim
đang xét. Như vậy mỗi cặp phim được cộng similarity một chiều duy nhất;
kết quả được cập nhật vào heap láng giềng của cả hai phim.

Heap giữ tối đa `num_neighbors` phần tử; phần tử yếu nhất có similarity
nhỏ nhất, nếu hòa thì `item_id` lớn nhất. Khi kết thúc fit, láng giềng
được sắp giảm dần theo similarity, hòa thì `item_id` tăng dần như trước.
Mỗi lần chỉ giữ tạm dictionary similarity của một phim và không tạo
ma trận similarity dày. Các danh sách rating chuẩn hóa và vị trí chỉ
dùng tạm trong lúc fit, thêm bộ nhớ tuyến tính theo số rating train.

Với user có `d_u` rating train, số đóng góp cặp giảm từ `d_u*(d_u-1)`
xuống `d_u*(d_u-1)/2`. Đây là giảm phép tính lặp, không đổi bậc độ phức
tạp: phần duyệt cặp vẫn `O(sum_u d_u^2)`, cộng chi phí heap và sắp xếp.
Chạy được trên `ml-latest-small` không bảo đảm tốc độ trên MovieLens
lớn hơn. Rating quá lớn làm tổng bình phương vượt giới hạn số thực
báo `InvalidDataError`. Công thức cosine, cách chọn k láng giềng toàn
cục và cách tính điểm không thay đổi.

**Cho C/D:** cả hai model đều gọi bằng `fit(splits.train)` và
`score(user_id, item_id)`. Service xử lý lọc đã xem, tập ứng viên, `top_k`
và phá hòa điểm. Không so trực tiếp giá trị điểm giữa hai model. Adapter
Cornac cần cùng dữ liệu và công thức tương ứng, không dùng nhãn test
để tạo điểm. Các test Models gọi qua API `fit/score`, có ví dụ tính tay,
ID lạ, cold-start, học lại, lỗi trạng thái và kiểm tra với Service.

#### Bổ sung Models phase 2 — đã triển khai

| Thành phần | API bổ sung | Hành vi |
|---|---|---|
| BaseRecommender | `fit_revision: int` chỉ đọc | Khởi đầu 0, tăng mỗi fit attempt, kể cả lỗi. |
| Cả ba model | `score_profile(ratings, item_id) -> float` | Chấm từ mapping rating được cung cấp, không tự ghép lịch sử ẩn hoặc sửa model chung. |
| Cả ba model | `prepare_profile(ratings) -> PreparedProfile` | Validate/copy profile, chuẩn bị một lần rồi dùng scorer cho nhiều phim. |
| PreparedProfile | `score(item_id) -> float`, `fit_revision: int` chỉ đọc | Snapshot của profile và model revision; refit thành công làm scorer cũ báo InvalidRequestError, model chưa fit/fit lỗi báo ModelNotFittedError. |
| ItemKNNRecommender | `item_neighbors(item_id) -> tuple[tuple[int, float], ...]` | Neighbor từ train, cosine giảm dần, hòa ID tăng; tuple chỉ đọc. Known cold item trả tuple rỗng; ID lạ là lỗi. |
| MatrixFactorizationRecommender | `__init__(num_factors=32, num_epochs=20, learning_rate=0.01, regularization=0.02, random_seed=42, profile_epochs=30, profile_learning_rate=0.01)` | Dot product, SGD trên rating đã biết, L2 theo từng rating; chưa có bias. |

MF nhận các latent factors có dấu; không coi ô thiếu là rating 0. Fold-in chỉ học
vector user tạm, giữ nguyên vector phim. ItemKNN profile dùng cùng công thức với
score cũ và graph neighbor đã chọn khi fit. Popularity validate profile rồi vẫn
trả bộ đếm train. Profile rỗng/không có tín hiệu được hỗ trợ: MF và ItemKNN trả
`-inf`; Popularity vẫn trả counts cho phim train-supported. Unknown ID vẫn là lỗi.

Mapping nhận ID phim int thuộc catalog và rating int/float dương hữu hạn, không
nhận bool/NaN/inf. Model không ép bước sao 0.5; UI chịu trách nhiệm thang điểm
hiển thị. Caller ghép lịch sử cũ và rating mới nếu cần, chuẩn bị profile mới sau
mỗi lần đổi rating. Prepared object trước đó giữ snapshot riêng đến khi refit.

`PreparedProfile`, `ProfileScorer`, `PreparedProfileScorer` là typing Protocol,
không phải lớp cha bắt buộc của các model; không dùng isinstance với chúng.
Không thêm abstract method profile vào Base. Các model chỉ tự chấm điểm,
việc chọn ứng viên, lọc phim đã chấm, fallback và Top-K thuộc caller/service.

Chi tiết: [API phase 2](phase2/API.md), [MF](phase2/MF_HANDOFF.md),
[ItemKNN](phase2/ITEMKNN_HANDOFF.md), [UML Model](models_uml.mmd).
NMF/BPR chưa được tích hợp vào bản chạy. Benchmark phase 2 nhận cả ba model;
CLI legacy `main.py` hiện vẫn cần D thêm lựa chọn MF.

### API của Service Layer (D)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `RecommendationService` | `__init__(self, models: Mapping[str, BaseRecommender]) -> None` | Tên model không rỗng; registry sao chép vào trong. Sai: `InvalidRequestError`. |
| `RecommendationService` | `recommend(self, user_id: int, top_k: int, model_name: str) -> list[Recommendation]` | Chỉ phim **có rating trong train nhưng user chưa có interaction trong train**, giảm dần theo điểm; hòa điểm thì `item_id` tăng. Số kết quả có thể ít hơn `top_k`. |

Service sở hữu quy tắc ứng viên/lọc đã xem, chọn model, ghép metadata phim và sắp thứ tự. Không tự tính điểm thuật toán. Lỗi: `InvalidRequestError` với ID/top_k sai; `UnknownModelError` với tên lạ; `ModelNotFittedError` nếu model chưa fit; `UnknownUserError` với user không trong catalog. `-inf` bị bỏ qua. `main.py` là CLI mỏng gọi loader, split, fit rồi Service, đã có luồng chạy từ CSV đến bảng gợi ý.

### API của Evaluation Layer (C)

| Lớp/hàm | Cách gọi | Đầu ra / lỗi |
|---|---|---|
| `RankingMetric` | `name: str`, `compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float` | Trừu tượng; kết quả từ 0 đến 1. |
| `RecallAtK` | `name == "recall_at_k"`; `compute(...) -> float` | `hits@K / len(relevant_items)`. |
| `NDCGAtK` | `name == "ndcg_at_k"`; `compute(...) -> float` | Binary DCG@K / IDCG@K; `DCG = Σ rel_i / log2(i+1)`, vị trí `i` bắt đầu từ 1. |
| `PrecisionAtK` | `name == "precision_at_k"`; `compute(...) -> float` | Số hit khác nhau trong K vị trí đầu chia K, kể cả khi danh sách ngắn hơn K. |
| `MAPAtK` / `MapAtK` | `name == "map_at_k"`; `compute(...) -> float` | Mỗi user trả AP@K, chia `min(len(relevant_items), top_k)`; Evaluator lấy trung bình để có MAP@K. `MapAtK` là alias của `MAPAtK`. |
| `Evaluator` | `__init__(self, *, relevance_threshold: float = 4.0) -> None` | Rating test `>= threshold` là relevant. |
| `Evaluator` | `evaluate(self, model: BaseRecommender, test_data: InteractionDataset, metrics: Sequence[RankingMetric], *, top_k: int) -> dict[str, float]` | Trung bình macro theo user có lịch sử train và ít nhất một relevant item hợp lệ trong test; key là `metric.name`. |

C cần kiểm tra `top_k > 0`, metrics không rỗng và tên không trùng, model đã fit, catalog test khớp train; báo lỗi nếu không có user relevant trong tập ứng viên. Benchmark chính chỉ lấy user có **ít nhất một interaction train**. Với mỗi user đó, relevant positives là rating `>= relevance_threshold` trong **test** và item thuộc tập ứng viên của Service trước khi gọi `score()`; user không còn relevant eligible bị bỏ khỏi mẫu số macro. Chỉ lấy `test_data` để xây nhãn relevant sau khi danh sách gợi ý đã được tạo. Gọi `RecommendationService.recommend()` để bảo đảm cùng tập ứng viên, bộ lọc train seen và cách phá hòa điểm. `ranked_items` là ID theo thứ tự; không có item lặp. Nếu `relevant_items` rỗng, metric không tự chia cho 0. `top_k` có thể lớn hơn số ứng viên. `dict[str, float]` chỉ chứa metric. Báo cáo thực nghiệm ghi riêng số user test, số user không có lịch sử train, số user không có relevant eligible, số user được tính metric và số cặp user–item positive bị loại vì item không có interaction train; không thêm các số đếm này vào API.

### Cornac benchmark (C)

`benchmarks/cornac_benchmark.py` chỉ là chương trình đối chứng ngoài package model. Train Cornac trên **đúng train**, chọn cấu hình trên **đúng validation**, báo cáo cuối trên **đúng test**. Cùng catalog, ứng viên train-supported, lọc train seen, nhãn rating `>= 4`, `top_k`, user đủ điều kiện và công thức metric; nếu Cornac có cơ chế đánh giá mặc định khác thì không dùng kết quả đó để so sánh trực tiếp. Ghi phiên bản Cornac, seed, cấu hình, số user, số ứng viên và số cold item loại khỏi test. Không chỉnh sửa Cornac.

`CornacRecommenderAdapter` ở `benchmarks/` thực hiện `BaseRecommender.fit/score`, rồi đi qua **cùng `Evaluator` → `RecommendationService` → `RankingMetric.compute`** như model tự viết. Adapter chuyển ID và gọi API chấm điểm của Cornac; cache một vector điểm cho user đang xét, xóa cache khi fit lại. Không đọc nhãn test để tạo điểm và không che lỗi engine bằng điểm giả. Adapter không nằm trong `src/cinerec/models/` và không thay thế model tự viết.

Benchmark có `--output` để ghi JSON cấu hình, phiên bản, population, số user/positive bị loại và kết quả bốn metrics. `--mock` được ghi rõ là dữ liệu mô phỏng; khi đã chọn dataset thật thì lỗi đọc/chia dữ liệu phải dừng, không tự chuyển sang mock. MostPop của Cornac đếm mọi interaction, khác công thức rating `>= 4` của Popularity tự viết; cần nêu khác biệt này khi phân tích, không khẳng định hai model đồng nhất. Cấu hình chạy thử cố định không phải kết quả tuning trên validation.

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

Các test dùng một `FixedRecommender(BaseRecommender)` có `_train` rỗng và `_get_score` trả điểm cố định, nhằm kiểm tra lifecycle và service. Fake này chỉ sống trong `tests/`, không được dùng để báo cáo kết quả thuật toán.

