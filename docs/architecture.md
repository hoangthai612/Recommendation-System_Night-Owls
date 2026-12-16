# Kiến trúc và UML CineRec

## Quyết định kiến trúc

Bốn phần A/B/C/D khớp yêu cầu đề bài. Các module kết nối qua `InteractionDataset` (catalog và một partition interaction), `BaseRecommender.fit/score`, `RecommendationService.recommend`, `RankingMetric.compute` và `Evaluator.evaluate`. Model chỉ đọc train. Service lọc phim đã xem và xếp hạng; Evaluator dùng service để có cùng quy tắc ứng viên. Cornac nằm ngoài code model tự viết. Không cần web app, database, event bus, dependency injection framework hay lớp `UserService` riêng.

**API và quy tắc đã thống nhất:** Giữ tên hàm, tham số và kiểu trả về hiện tại; candidate policy dùng item có interaction trong train; split theo từng user với seed 42 và tỷ lệ mặc định 80/10/10. Quy tắc làm tròn và điều kiện đánh giá ở [API giữa các module](module_contracts.md). Các sơ đồ dưới đây là Mermaid source; **chưa xác minh render bằng Mermaid/GitHub**.

Điểm thay đổi so với phác thảo ban đầu: thêm `entities/`, `InteractionDataset`, `DatasetSplits`, `Recommendation`, `DataRepository`, `RankingMetric` và `benchmarks/` để kiểu giao tiếp rõ và giữ Cornac tách biệt. `split_interactions` là hàm vì chưa cần trạng thái hay đa hình. Không tạo lớp chỉ để bọc một hàm. `BaseRecommender` có lifecycle chung; các thuật toán chỉ hiện thực hook riêng. Chi tiết API ở [API giữa các module](module_contracts.md).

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

Mũi tên A → S biểu thị dữ liệu catalog/train được service lấy qua `model.training_data`, không phải dependency riêng đến repository. Cornac benchmark là mã chạy ngoài `src/cinerec/models`. Service chỉ xét phim có ít nhất một rating trong train và user chưa xem; quy tắc này loại các phim cold trong `movies.csv`. Adapter Cornac và model tự viết đi qua cùng `Evaluator` → `RecommendationService` → `RankingMetric.compute`. Loader, splitter, hai model, adapter, Evaluator và CLI đã có code tích hợp; kết quả kiểm tra ở [Integration check](integration_check.md).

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
      +bool is_fitted
      +InteractionDataset training_data
      +int fit_revision
      +fit(train_data) void
      +score(user_id, item_id) float
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
      #_train(train_data) void
      #_get_score(user_id, item_id) float
    }
    class PopularityRecommender {
      #_train(train_data) void
      #_get_score(user_id, item_id) float
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) PreparedProfile
    }
    class ItemKNNRecommender {
      +int num_neighbors
      #_train(train_data) void
      #_get_score(user_id, item_id) float
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) PreparedProfile
      +item_neighbors(item_id) tuple
    }
    class MatrixFactorizationRecommender {
      +int num_factors
      +int num_epochs
      +float learning_rate
      +float regularization
      +int random_seed
      +int profile_epochs
      +float profile_learning_rate
      #_train(train_data) void
      #_get_score(user_id, item_id) float
      #_predict_by_index(user_index, movie_index) float
      #_fold_in_user(ratings) list
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) _PreparedMFProfile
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
    class PrecisionAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class MAPAtK {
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
    BaseRecommender <|-- MatrixFactorizationRecommender
    RankingMetric <|-- RecallAtK
    RankingMetric <|-- NDCGAtK
    RankingMetric <|-- PrecisionAtK
    RankingMetric <|-- MAPAtK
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
    class MovieMetadata {
      +int item_id
      +tuple genres
      +from_raw(item_id, raw_genres) MovieMetadata
    }
    class DataRepository {
      <<abstract>>
      +load() InteractionDataset
      +load_movie_metadata() dict
    }
    class BaseMovieLensRepository {
      <<abstract>>
      +Path data_dir
      +str movies_filename*
      +str ratings_filename*
      +iter_movie_rows(movies_path)* list
      +iter_rating_rows(ratings_path)* list
      +validate_data_dir() void
      +load() InteractionDataset
      +load_movie_metadata() dict
    }
    class MovieLensRepository {
      +str movies_filename
      +str ratings_filename
      +iter_movie_rows(movies_path) list
      +iter_rating_rows(ratings_path) list
    }
    class MovieLens1MRepository {
      +str movies_filename
      +str ratings_filename
      +iter_movie_rows(movies_path) list
      +iter_rating_rows(ratings_path) list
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
    class DataSplitter {
      <<abstract>>
      +str policy_name*
      +params_dict() dict
      +split(dataset) DatasetSplits
    }
    class StratifiedSplitter {
      +str policy_name
      +params_dict() dict
      +split(dataset) DatasetSplits
    }
    class RatioSplitter {
      +str policy_name
      +params_dict() dict
      +split(dataset) DatasetSplits
    }
    class GlobalTemporalSplitter {
      +str policy_name
      +params_dict() dict
      +from_quantiles(dataset, train_ratio, validation_ratio) GlobalTemporalSplitter
      +split(dataset) DatasetSplits
    }
    class SplitterFactory {
      -dict _registry
      +create(policy_name, **kwargs) DataSplitter
    }
    DataRepository <|-- BaseMovieLensRepository
    BaseMovieLensRepository <|-- MovieLensRepository
    BaseMovieLensRepository <|-- MovieLens1MRepository
    BaseMovieLensRepository ..> InteractionDataset : parses
    BaseMovieLensRepository ..> MovieMetadata : creates
    DatasetSplits *-- InteractionDataset
    DataSplitter <|-- StratifiedSplitter
    DataSplitter <|-- RatioSplitter
    DataSplitter <|-- GlobalTemporalSplitter
    DataSplitter ..> InteractionDataset : reads
    DataSplitter ..> DatasetSplits : creates
    SplitterFactory ..> DataSplitter : creates
```

Hàm cấp module:
- `create_repository(data_dir, *, dataset_format="auto") -> DataRepository` trong `loaders.py` tự nhận diện `ml-latest-small` (CSV UTF-8) hoặc `ml-1m` (DAT `::` `latin-1`).
- `split_interactions(dataset, *, validation_fraction=0.1, test_fraction=0.1, random_seed=42)` giữ nguyên hành vi Phase 1 (bọc `StratifiedSplitter`).
- `compute_temporal_cutoffs(dataset, *, train_ratio=0.8, validation_ratio=0.1)` và `split_interactions_by_time(dataset, *, train_end, validation_end)` trong `splitter.py` phục vụ protocol `global-time` (xử lý tất định timestamp đồng hạng, giữ user/item cold trong catalog).

Áp dụng mẫu thiết kế: **Template Method** (`BaseMovieLensRepository`), **Strategy** (`DataSplitter` cùng 3 chiến lược), và **Simple Factory** (`SplitterFactory` dạng instance-based). Chi tiết quy ước xem tại [API giữa các module](module_contracts.md) và [API phase 2](phase2/API.md).

### B — Model (Phase 2)

Ba model đang triển khai là Popularity, ItemKNN và MF. NMF/BPR chỉ là prototype
tham khảo ngoài repo. [Mermaid source riêng](models_uml.mmd).

`BaseRecommender` là class thường, không phải ABC. `fit → _fit_impl → _train`
và `score → _score_impl → _get_score` giữ lifecycle/validation chung.
`is_fitted`, `training_data`, `fit_revision` là property chỉ đọc; revision tăng
mỗi fit attempt, kể cả lần lỗi. Model chỉ học từ train.

```mermaid
classDiagram
    direction TB
    class BaseRecommender {
      -InteractionDataset _training_data
      -int _fit_revision
      -set _user_ids
      -set _item_ids
      +bool is_fitted
      +InteractionDataset training_data
      +int fit_revision
      +fit(train_data) void
      +score(user_id, item_id) float
      #_fit_impl(train_data) void
      #_score_impl(user_id, item_id) float
      #_train(train_data) void
      #_get_score(user_id, item_id) float
    }
    class PopularityRecommender {
      -dict _positive_cnt
      #_train(train_data) void
      #_get_score(user_id, item_id) float
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) _PreparedPopularityProfile
    }
    class ItemKNNRecommender {
      +int num_neighbors
      -dict _user_ratings
      -dict _item_ratings
      -dict _item_norms
      -dict _neighbors
      #_train(train_data) void
      #_build_neighbors() void
      #_add_neighbor(heap, item_id, similarity) void
      #_get_score(user_id, item_id) float
      #_score_with_ratings(ratings, item_id) float
      +item_neighbors(item_id) tuple
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) _PreparedItemKNNProfile
    }
    class MatrixFactorizationRecommender {
      +int num_factors
      +int num_epochs
      +float learning_rate
      +float regularization
      +int random_seed
      +int profile_epochs
      +float profile_learning_rate
      -dict _user_to_index
      -dict _item_to_index
      -list _user_latent_factors
      -list _movie_latent_factors
      #_train(train_data) void
      #_get_score(user_id, item_id) float
      #_predict_by_index(user_index, movie_index) float
      #_fold_in_user(ratings) list
      +score_profile(ratings, item_id) float
      +prepare_profile(ratings) _PreparedMFProfile
    }
    class ProfileScorer {
      <<Protocol>>
      +score_profile(ratings, item_id) float
    }
    class PreparedProfileScorer {
      <<Protocol>>
      +prepare_profile(ratings) PreparedProfile
    }
    class PreparedProfile {
      <<Protocol>>
      +int fit_revision
      +score(item_id) float
    }
    class _PreparedPopularityProfile {
      -PopularityRecommender _model
      -int _fit_revision
      +int fit_revision
      +score(item_id) float
    }
    class _PreparedItemKNNProfile {
      -ItemKNNRecommender _model
      -dict _ratings
      -int _fit_revision
      +int fit_revision
      +score(item_id) float
    }
    class _PreparedMFProfile {
      -MatrixFactorizationRecommender _model
      -tuple _user_vector
      -int _fit_revision
      +int fit_revision
      +score(item_id) float
    }
    BaseRecommender <|-- PopularityRecommender
    PreparedProfileScorer <|.. PopularityRecommender : structural
    PreparedProfile <|.. _PreparedPopularityProfile : structural
    PopularityRecommender ..> _PreparedPopularityProfile : creates
    _PreparedPopularityProfile --> PopularityRecommender : references
    BaseRecommender <|-- ItemKNNRecommender
    PreparedProfileScorer <|.. ItemKNNRecommender : structural
    PreparedProfile <|.. _PreparedItemKNNProfile : structural
    ItemKNNRecommender ..> _PreparedItemKNNProfile : creates
    _PreparedItemKNNProfile --> ItemKNNRecommender : references
    BaseRecommender <|-- MatrixFactorizationRecommender
    PreparedProfileScorer <|.. MatrixFactorizationRecommender : structural
    PreparedProfile <|.. _PreparedMFProfile : structural
    MatrixFactorizationRecommender ..> _PreparedMFProfile : creates
    _PreparedMFProfile --> MatrixFactorizationRecommender : references
    ProfileScorer <|-- PreparedProfileScorer
    PreparedProfileScorer ..> PreparedProfile : returns
```

- Đường kế thừa liền là kế thừa thật trong Python. Realization nét đứt có nhãn
  `structural` là đáp ứng Protocol theo cấu trúc, không phải khai báo kế thừa trực
  tiếp. PreparedProfileScorer thực sự kế thừa ProfileScorer. Các Protocol không
  runtime_checkable; không kiểm tra isinstance với chúng.
- Popularity đếm rating train >=4. Profile được validate nhưng không thay bộ đếm.
- ItemKNN giữ rating thưa, norm và neighbor từ train. Score và profile scoring dùng
  chung `_score_with_ratings`; không chọn lại neighbor hay tính cosine từ profile.
  `item_neighbors` trả tuple chỉ đọc, similarity giảm dần, hòa thì ID tăng.
- MF học vector user/phim bằng SGD trên rating đã biết. Fold-in chỉ học vector
  user tạm, giữ nguyên vector phim và model chung. `_fold_in_user` trả list hoặc
  None nếu không có rating được hỗ trợ; `_PreparedMFProfile._user_vector` là tuple
  hoặc None. Điểm dot product không bị giới hạn bởi thang sao.
- Prepared ItemKNN giữ bản copy rating; prepared MF giữ vector riêng. Các prepared
  scorer tham chiếu model và snapshot revision. Sau refit thành công, scorer cũ
  báo InvalidRequestError; model chưa fit hoặc fit lỗi báo ModelNotFittedError.
- Profile API là khả năng bổ sung, không ép Base có abstract method mới. Caller
  gọi prepare_profile một lần rồi score từng ứng viên. Luồng dưới đây là code
  app.py hiện tại, không phải method profile mới của RecommendationService.

```mermaid
sequenceDiagram
    actor U as User
    participant A as app.py
    participant M as Model da fit
    participant P as PreparedProfile
    U->>A: Rating moi
    A->>A: Ghep lich su train va rating moi
    A->>M: prepare_profile(ratings)
    Note over M: Validate profile; MF fold-in user tam
    M-->>A: Scorer gan fit_revision
    loop Moi phim train ho tro va chua cham
      A->>P: score(item_id)
      P->>M: Kiem tra fitted va revision, tinh diem
      M-->>P: ranking_score
      P-->>A: ranking_score
    end
    A->>A: Bo -inf, diem giam dan, hoa ID tang, lay Top-K
    A-->>U: Goi y moi
```

Chi tiết: [API phase 2](phase2/API.md), [MF](phase2/MF_HANDOFF.md),
[ItemKNN](phase2/ITEMKNN_HANDOFF.md).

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
    class PrecisionAtK {
      +compute(relevant_items, ranked_items, top_k) float
    }
    class MAPAtK {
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
    RankingMetric <|-- PrecisionAtK
    RankingMetric <|-- MAPAtK
    Evaluator ..> RankingMetric : computes
    Evaluator ..> BaseRecommender : accepts
```

### D — Service

```mermaid
classDiagram
    class RecommendationService {
      -dict _models
      -dict _index_cache
      -str _default_fallback
      +__init__(models, default_fallback) void
      +list_models() tuple
      +recommend(user_id, top_k, model_name, fallback_model) list
      +recommend_hybrid(user_id, top_k, weights, normalization) list
    }
    class _TrainIndex {
      +InteractionDataset train_data
      +frozenset user_ids
      +tuple train_supported_movies
      +Mapping seen_by_user
      +build(train_data) _TrainIndex
    }
    class ModelArtifact {
      +BaseRecommender model
      +str model_name
      +dict model_params
      +int random_seed
      +tuple split_fractions
      +str trained_at_iso
      +int train_interaction_count
      +int format_version
      +str split_policy
      +dict split_params
      +str dataset_fingerprint
      +from_fitted_model(model, model_name) ModelArtifact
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
    RecommendationService *-- _TrainIndex : caches
    RecommendationService ..> Recommendation : creates
    Recommendation --> Movie : refers to
    ModelArtifact o-- BaseRecommender : persists
```

Hàm cấp module trong `src/cinerec/services/model_store.py`:
- `save_model_artifact(artifact, path) -> Path`: kiểm tra `ModelArtifact`/`is_fitted` và ghi nguyên tử ra đĩa.
- `load_model_artifact(path) -> ModelArtifact`: nạp và xác thực schema, `format_version`, `is_fitted` và số lượng interaction.
- `compute_dataset_fingerprint(dataset) -> str`: tính SHA-256 tất định cho `InteractionDataset`.

Lớp nội bộ `_TrainIndex` trong `src/cinerec/services/recommendation_service.py` tiền sắp xếp `train_supported_movies` theo `item_id` và cache danh sách phim user đã xem trong train theo từng model.

## Tự phản biện theo tiêu chí OOP

**Điều kiện triển khai:** Quy tắc split, candidate set và API đã chốt trong `module_contracts.md`. Benchmark chính xét user có lịch sử train và ít nhất một relevant item hợp lệ ở test; báo cáo số user/cold item bị loại. User có trong catalog nhưng chưa có lịch sử train là cold-start; model chọn fallback hoặc `-inf` và ghi rõ chính sách. Không dùng kết quả test để tune model hoặc tạo score. Công thức Recall/NDCG phải được kiểm bằng ví dụ tính tay. Service hiện duyệt toàn bộ catalog cho mỗi yêu cầu, chấp nhận được với `ml-latest-small` nhưng không mở rộng trực tiếp cho dữ liệu lớn. ItemKNN không được tạo ma trận tương đồng dày `num_items × num_items` như cách mặc định; riêng 9.742 phim đã cần khoảng 760 MB ở `float64`, chưa kể overhead.

**Nên cải thiện trong quá trình triển khai:** A thêm test file lỗi và tỉ lệ split; B cache tập ID/ma trận trong model để tránh tính lại, nhưng không đổi API; C báo cáo số user relevant và số ứng viên; D đổi `main.py` thành CLI có thông báo lỗi hữu ích. Review chéo theo đúng phần phụ thuộc A→B/C/D, B→C/D.

**Phạm vi model phase 2:** Popularity, ItemKNN và MF đã có lifecycle fit/score,
profile API và prepared scorer. MF hỗ trợ fold-in, ItemKNN có accessor neighbor
chỉ đọc. NMF/BPR chưa tích hợp. UML Model cập nhật theo code ngày 13/12/2026;
UML riêng A/C/D giữ nguyên để owner tương ứng cập nhật.

