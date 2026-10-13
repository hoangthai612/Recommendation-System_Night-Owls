# Kiến trúc và UML CineRec

## Quyết định kiến trúc

Bốn phần A/B/C/D khớp yêu cầu đề bài. Hợp đồng chung là `InteractionDataset` (catalog và một partition interaction), `BaseRecommender.fit/score`, `RecommendationService.recommend`, `RankingMetric.compute` và `Evaluator.evaluate`. Model chỉ đọc train. Service lọc phim đã xem và xếp hạng; Evaluator dùng service để có cùng quy tắc ứng viên. Cornac nằm ngoài code model tự viết. Không cần web app, database, event bus, dependency injection framework hay lớp `UserService` riêng.

**Trạng thái duyệt 13/10/2026:** Các chữ ký public giữ nguyên. Chính sách ứng viên train-supported đã có trong Service nhưng vẫn là **ĐỀ XUẤT — CẦN DUYỆT** của cả nhóm. Tỷ lệ split **80/10/10 đã chốt theo xác nhận mới**; mã đã đổi mặc định tương ứng. Cách chia theo từng user với seed 42 vẫn là **ĐỀ XUẤT — CẦN DUYỆT**. Xem bảng trạng thái trong [module_contracts.md](module_contracts.md). Các sơ đồ dưới đây là Mermaid source; **chưa xác minh render bằng Mermaid/GitHub**.

Điểm thay đổi so với phác thảo ban đầu: thêm `entities/`, `InteractionDataset`, `DatasetSplits`, `Recommendation`, `DataRepository`, `RankingMetric` và `benchmarks/` để kiểu giao tiếp rõ và giữ Cornac tách biệt. `split_interactions` là hàm vì chưa cần trạng thái hay đa hình. Không tạo lớp chỉ để bọc một hàm. `BaseRecommender` có lifecycle chung; các thuật toán chỉ hiện thực hook riêng. Hợp đồng chi tiết ở [module_contracts.md](module_contracts.md).

## 1. Kiến trúc tổng thể

```mermaid
flowchart LR
    U[Người dùng / CLI] -->|user_id, top_k, model_name| S[Recommendation Service]
    A[Data Layer: load + split 80/10/10] -->|train InteractionDataset| M[Recommendation Model]
    M -->|score user/movie| S
    A -->|catalog + train seen| S
    S -->|Top-K Recommendation| U
    A -->|test InteractionDataset| E[Evaluation Layer]
    M -->|model đã fit| E
    E -->|gọi cùng chính sách Top-K| S
    A -->|cùng train/validation/test| C[Cornac benchmark bên ngoài]
    C -->|xếp hạng để so cùng metrics| E
```

Mũi tên A → S biểu thị dữ liệu catalog/train được service lấy qua `model.training_data`, không phải dependency riêng đến repository. Cornac benchmark là mã chạy ngoài `src/cinerec/models`. Service hiện chỉ xét phim có ít nhất một rating trong train và user chưa xem; quy tắc này loại các phim cold trong `movies.csv`. Khi C triển khai, adapter Cornac và model tự viết đều phải đi qua cùng `Evaluator` → `RecommendationService` → `RankingMetric.compute`. Chưa có thuật toán, adapter hay Evaluator hoạt động trong bộ khung.

## 2. UML class diagram

```mermaid
classDiagram
    class User {
      +int user_id
    }
    class Movie {
      +int item_id
      +str title
    }
    class Interaction {
      +int user_id
      +int item_id
      +float rating
      +int timestamp
    }
    class Recommendation {
      +Movie movie
      +float ranking_score
    }
    class InteractionDataset {
      +tuple users
      +tuple movies
      +tuple interactions
      +with_interactions(interactions) InteractionDataset
    }
    class DatasetSplits {
      +InteractionDataset train
      +InteractionDataset validation
      +InteractionDataset test
    }
    class DataRepository {
      <<abstract>>
      +load() InteractionDataset
    }
    class MovieLensRepository {
      +Path data_dir
      +load() InteractionDataset
    }
    class BaseRecommender {
      <<abstract>>
      +bool is_fitted
      +InteractionDataset training_data
      +fit(train_data) void
      +score(user_id, item_id) float
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class PopularityRecommender {
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class ItemKNNRecommender {
      +int num_neighbors
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class RankingMetric {
      <<abstract>>
      +str name
      +compute(relevant_items, ranked_items, top_k) float
    }
    class RecallAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class NDCGAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class Evaluator {
      +float relevance_threshold
      +evaluate(model, test_data, metrics, top_k) dict
    }
    class RecommendationService {
      -dict _models
      +recommend(user_id, top_k, model_name) list
    }
    DataRepository <|-- MovieLensRepository
    BaseRecommender <|-- PopularityRecommender
    BaseRecommender <|-- ItemKNNRecommender
    RankingMetric <|-- RecallAtK
    RankingMetric <|-- NDCGAtK
    InteractionDataset o-- User : catalog
    InteractionDataset o-- Movie : catalog
    InteractionDataset o-- Interaction : records
    DatasetSplits *-- InteractionDataset : partitions
    Recommendation --> Movie : refers to
    MovieLensRepository ..> InteractionDataset : creates
    BaseRecommender --> InteractionDataset : trained on
    RecommendationService o-- BaseRecommender : registry
    RecommendationService ..> Recommendation : creates
    Evaluator ..> BaseRecommender : evaluates
    Evaluator ..> RankingMetric : calls
    Evaluator ..> RecommendationService : same ranking policy
```

Catalog/record dùng aggregation vì `User`, `Movie`, `Interaction` là value object có thể chia sẻ giữa các partition; không mô tả sở hữu vòng đời độc quyền. `DatasetSplits` chứa ba partition nên dùng composition. `Interaction` chỉ giữ ID, không có cạnh giả đến User/Movie. `Recommendation` tham chiếu Movie. Mũi tên chấm là dependency gọi/tạo, không phải kế thừa.

## 3. Sequence: yêu cầu Top-K

```mermaid
sequenceDiagram
    actor U as Người dùng
    participant CLI as main.py
    participant S as RecommendationService
    participant M as BaseRecommender
    participant D as InteractionDataset train
    U->>CLI: user_id, top_k, model_name
    CLI->>S: recommend(user_id, top_k, model_name)
    S->>M: training_data
    M-->>S: D
    S->>D: đọc catalog, item có rating train và interaction đã xem
    loop mỗi phim có rating train mà user chưa xem
      S->>M: score(user_id, item_id)
      M-->>S: ranking_score
    end
    S->>S: bỏ -inf, sắp điểm giảm, hòa theo item_id
    S-->>CLI: list[Recommendation] tối đa top_k
    CLI-->>U: ID, tiêu đề, điểm
```

## 4. UML nhỏ theo thành viên

### A — Data

```mermaid
classDiagram
    class DataRepository {
      <<abstract>>
      +load() InteractionDataset
    }
    class MovieLensRepository {
      +Path data_dir
      +load() InteractionDataset
    }
    class InteractionDataset {
      +tuple users
      +tuple movies
      +tuple interactions
      +with_interactions(interactions) InteractionDataset
    }
    class DatasetSplits {
      +InteractionDataset train
      +InteractionDataset validation
      +InteractionDataset test
    }
    DataRepository <|-- MovieLensRepository
    MovieLensRepository ..> InteractionDataset : parses
    DatasetSplits *-- InteractionDataset
```

`split_interactions(dataset, validation_fraction, test_fraction, random_seed)` là hàm dùng `InteractionDataset` và tạo `DatasetSplits`.

Tỷ lệ train/validation/test **80/10/10 đã chốt** và là mặc định của hàm. Đề xuất còn cần nhóm duyệt: split ngẫu nhiên theo từng user, seed 42 và quy tắc làm tròn/giữ user trong train. UML mô tả chữ ký và quan hệ lớp; hàm split vẫn chưa được hiện thực.

### B — Model

```mermaid
classDiagram
    class BaseRecommender {
      <<abstract>>
      +fit(train_data) void
      +score(user_id, item_id) float
      +bool is_fitted
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class PopularityRecommender {
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class ItemKNNRecommender {
      +int num_neighbors
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
    }
    class InteractionDataset {
      +tuple interactions
    }
    BaseRecommender <|-- PopularityRecommender
    BaseRecommender <|-- ItemKNNRecommender
    BaseRecommender --> InteractionDataset : uses train
```

### C — Evaluation

```mermaid
classDiagram
    class RankingMetric {
      <<abstract>>
      +str name
      +compute(relevant_items, ranked_items, top_k) float
    }
    class RecallAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class NDCGAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class Evaluator {
      +float relevance_threshold
      +evaluate(model, test_data, metrics, top_k) dict
    }
    class BaseRecommender {
      +score(user_id, item_id) float
    }
    RankingMetric <|-- RecallAtK
    RankingMetric <|-- NDCGAtK
    Evaluator ..> RankingMetric : computes
    Evaluator ..> BaseRecommender : accepts
```

### D — Service

```mermaid
classDiagram
    class RecommendationService {
      -dict _models
      +recommend(user_id, top_k, model_name) list
    }
    class BaseRecommender {
      +InteractionDataset training_data
      +score(user_id, item_id) float
    }
    class Recommendation {
      +Movie movie
      +float ranking_score
    }
    class Movie {
      +int item_id
      +str title
    }
    RecommendationService o-- BaseRecommender : model registry
    RecommendationService ..> Recommendation : creates
    Recommendation --> Movie : refers to
```

## Tự phản biện theo tiêu chí OOP

**Bắt buộc sửa/khóa trước khi làm:** Quy tắc split và candidate set phải cố định để tránh leakage và so Cornac sai; tên/kiểu API và cách xử lý user mới phải được cả nhóm ký duyệt. Benchmark chính xét user có lịch sử train và ít nhất một relevant item hợp lệ ở test; báo cáo số user/cold item bị loại. Không dùng kết quả test để tune model hoặc tạo score. Công thức Recall/NDCG phải được kiểm bằng ví dụ tính tay. Service hiện duyệt toàn bộ catalog cho mỗi yêu cầu, chấp nhận được với `ml-latest-small` nhưng không mở rộng trực tiếp cho dữ liệu lớn. ItemKNN không được tạo ma trận tương đồng dày `num_items × num_items` như cách mặc định; riêng 9.742 phim đã cần khoảng 760 MB ở `float64`, chưa kể overhead.

**Nên cải thiện trong quá trình triển khai:** A thêm test file lỗi và tỉ lệ split; B cache tập ID/ma trận trong model để tránh tính lại, nhưng không đổi API; C báo cáo số user relevant và số ứng viên; D đổi `main.py` thành CLI có thông báo lỗi hữu ích. Review chéo theo đúng phần phụ thuộc A→B/C/D, B→C/D.

**Để sau nếu còn thời gian:** Matrix Factorization, tối ưu vector hóa, giao diện web, nhiều kiểu đánh giá. Với 30 ngày, ưu tiên một model tự viết chạy đúng và giải thích được, hai metrics đúng, Cornac cùng quy trình. `Popularity` là baseline hữu ích; `ItemKNN` chỉ nên giữ nếu còn đủ thời gian kiểm chứng. Việc có nhiều lớp chỉ có giá trị khi chúng bảo vệ hợp đồng, lifecycle và thay thế model/metric được bằng đa hình.

