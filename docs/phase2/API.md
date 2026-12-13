# Hợp đồng tích hợp Phase 2 — v0.1

Ngày 04/12/2026. Đây là bản chuẩn bị cho A/B/C/D review, không tuyên bố cả nhóm
đã duyệt mọi chữ ký mới. Đổi API cần sửa tài liệu, `.pyi`, implementation và test
trong cùng PR; ghi người bị ảnh hưởng. API phase 1 vẫn theo `docs/module_contracts.md`.

## 1. Giữ nguyên hợp đồng cũ

```python
BaseRecommender.fit(train_data: InteractionDataset) -> None
BaseRecommender.score(user_id: int, item_id: int) -> float
RecommendationService.recommend(user_id: int, top_k: int, model_name: str) -> list[Recommendation]
Evaluator.evaluate(model, test_data, metrics, *, top_k: int) -> dict[str, float]
```

Không đổi Movie(item_id,title), Interaction, dataset, tên ID, mặc định split cũ,
hook `_fit_impl/_score_impl` và `_train/_get_score`. Không thêm abstract method
profile bắt buộc vào Base. Model/fake/adapter cũ không bị ép hỗ trợ luồng mới.
`score`: điểm hữu hạn hoặc `-inf`; cao hơn xếp trước. ID ngoài catalog gây lỗi,
khác known cold user/item. Không đổi `-inf` thành 0 hoặc tự nuốt mọi lỗi.

## 2. A bàn giao cho B/C/D

```python
create_repository(data_dir: Path, *, dataset_format: str = "auto") -> DataRepository
repository.load() -> InteractionDataset
repository.load_movie_metadata() -> dict[int, MovieMetadata]
MovieMetadata(item_id: int, genres: tuple[str, ...])
split_interactions_by_time(dataset, *, train_end: int, validation_end: int) -> DatasetSplits
compute_temporal_cutoffs(dataset, *, train_ratio=0.8, validation_ratio=0.1) -> tuple[int, int]
```

- `auto`: CSV small hoặc DAT 1M. Nếu cùng folder có đủ cả hai định dạng thì báo
  `InvalidDataError` yêu cầu format tường minh; không đoán. Thiếu thư mục hoặc thiếu
  cặp file nhận diện ở `create_repository(..., dataset_format="auto")`:
  `FileNotFoundError` (`OSError`); `dataset_format` hoặc `data_dir` sai kiểu:
  `InvalidRequestError`. Riêng `MovieLensRepository.load()` /
  `MovieLens1MRepository.load()` và `.load_movie_metadata()` giữ `InvalidDataError`
  khi thiếu thư mục/file để tương thích ngược Phase 1.
- CSV UTF-8, header; DAT `::`, không header, movies latin-1. Users lấy theo hợp
  đồng catalog của A, không bắt B parse users.dat. Giữ ID gốc; B tự map index.
- Genres rỗng/`(no genres listed)` → tuple rỗng; strip/dedupe/sort. Không sửa Movie.
- Temporal: train `ts < train_end`; val `train_end <= ts < validation_end`;
  test `ts >= validation_end`. timestamp None → InvalidDataError. Cutoffs không
  hợp lệ → InvalidRequestError. Không tự đẩy rating qua biên để ép đủ 80/10/10.
- Chốt mốc bằng train/validation policy trước khi xem chất lượng test; giữ cold
  users/items trong catalog. GlobalRatio và legacy per-user là hai protocol khác.
- `SplitterFactory().create(policy, **kwargs)` (instance-based, tự nạp sẵn 3 policy mặc định)
  là facade đề xuất của A; policy `legacy-random|global-time|global-ratio`.
- Quy tắc phân vị & timestamp đồng hạng (ties) của `compute_temporal_cutoffs(dataset, *, train_ratio=0.8, validation_ratio=0.1)`:
  sắp xếp tăng dần toàn bộ `timestamps` (`n = len(timestamps)`), tính
  `train_idx = math.floor(n * train_ratio)` và
  `val_idx = math.floor(n * (train_ratio + validation_ratio))`, đặt
  `train_end = timestamps[train_idx]` và `validation_end = timestamps[val_idx]`.
  Mọi tương tác có cùng `timestamp` luôn đi vào cùng một phân vùng theo biên
  `< train_end`, `train_end <= ts < validation_end`, `>= validation_end` (tuyệt đối
  không xé lẻ tie hay đẩy rating qua biên). Nếu `train_end >= validation_end` hoặc
  `timestamps[0] >= train_end` (do ties hoặc không đủ mốc phân biệt) thì báo
  `InvalidDataError`. Quy tắc tất định 100%, bất biến với thứ tự đầu vào và đã được
  kiểm thử trong `tests/test_data.py`.

## 3. B: profile scoring chung

Đã triển khai trên Popularity, ItemKNN và MF. Protocol tại
`src/cinerec/models/profile_scorer.py`; chữ ký tham khảo tại
`contracts/phase2/models.pyi`. UML: [Model phase 2](../models_uml.mmd).

```python
score_profile(ratings: Mapping[int, float], item_id: int) -> float
prepare_profile(ratings: Mapping[int, float]) -> PreparedProfile
PreparedProfile.score(item_id: int) -> float
PreparedProfile.fit_revision: int  # snapshot revision lúc chuẩn bị
```

`ratings` là `{item_id: rating}` chỉ gồm phản hồi được phép thấy. Không có user_id,
nên phục vụ được guest hoặc user hiện có. Kiểm tra fitted, Mapping, key int dương
đúng catalog, rating int/float hữu hạn >0 (không bool). Catalog item chưa có train
support được chấp nhận nhưng không dùng để học profile; không tạo vector ngẫu
nhiên rồi coi là bằng chứng. Sai mapping/rating → InvalidDataError; ID lạ →
UnknownItemError; chưa fit → ModelNotFittedError. Không sửa mapping người gọi.

- ItemKNN giữ nguyên norm/cosine/top-neighbors; chỉ thay nguồn rating dùng khi
  score. Không có neighbor giao profile → `-inf`.
- Popularity validate profile rồi bỏ qua sở thích, giữ số rating train >=4.
- MF giữ toàn bộ vector item (và tham số cộng đồng nếu có), chỉ học vector user
  mới bằng fold-in. Không reuse vector đã học từ full hidden history của target user.
- Empty profile: ItemKNN/MF trả `-inf` cho mọi item hợp lệ. Popularity vẫn dùng
  counts. Profile chỉ có item unsupported cũng được xử lý như thiếu tín hiệu.
- Candidate chưa có vector item học được → MF trả `-inf`. Unknown ID vẫn là lỗi.
- `score_profile` giữ tương thích interface C đề xuất, nhưng **D/C ưu tiên
  prepare_profile một lần cho mỗi profile/revision**, rồi gọi prepared.score
  cho mọi candidate. Không chạy SGD fold-in trong vòng lặp cho từng phim.
- Khi nhận câu trả lời mới, caller cần tạo prepared profile mới để dùng rating mới;
  prepared object cũ vẫn giữ snapshot rating/vector riêng, không tự cập nhật.
  Refit làm prepared profile cũ hết hiệu lực. Sau fit attempt phải báo
  ModelNotFittedError nếu model chưa fit, hoặc InvalidRequestError nếu lệch revision.
- Không chia sẻ/cập nhật vector user tạm giữa hai session. Không lưu cache profile
  không giới hạn. Bản đầu không cần cache toàn cục; giữ prepared object ở request/session.
- Fold-in deterministic theo cấu hình, seed và profile canonical sort. Không nhận
  test/targets hoặc dùng đáp án ẩn để dừng tối ưu.

Protocol không runtime_checkable: không `isinstance(x, ProfileScorer)`. Kiểm tra
method callable/capability ở boundary; thiếu profile support phải báo rõ, không
âm thầm đổi sang model khác. Không gọi helper private của B từ Service/selector.

### Neighbor và revision

```python
ItemKNNRecommender.item_neighbors(item_id: int) -> tuple[tuple[int, float], ...]
BaseRecommender.fit_revision: int  # property chỉ đọc
```

Neighbor là `(neighbor_id, similarity)`, cosine giảm dần, hòa ID tăng; tuple độc
lập không cho caller sửa model. Fitted+known item nhưng không support trả `()`;
unknown item gây UnknownItemError. Accessor chỉ có trên ItemKNN, không ép MF có
neighbor graph. Adaptive question selector dựa graph phải công bố phụ thuộc này.
Selector fixed/random có thể dùng với MF; graph adaptive cho MF chưa được chốt.

fit_revision khởi đầu 0, tăng **mỗi lần gọi fit**, kể cả lần lỗi; đặt trước reset/
validation. D kiểm tra revision của cả primary/fallback. Giữ nguyên quy tắc phase 1:
fit thất bại → is_fitted=False, score và training_data bị chặn. Base đã triển khai fit_revision.

## 4. MF cơ bản và fold-in

Tên runtime `MatrixFactorizationRecommender`; demo và benchmark phase 2 đã nhận MF.
Implementation ở `models/matrix_factorization.py` đã export từ Models; xem
[MF_HANDOFF.md](MF_HANDOFF.md) để gọi API và biết kết quả test. CLI registry do D tích hợp.

Điểm hiện tại là dot product: `pred(u,i) = dot(p_u, q_i)`. Mỗi rating đã biết có
loss `0.5 * error^2 + 0.5 * regularization * (norm(user)^2 + norm(item)^2)`.
SGD cập nhật hai vector từ giá trị trước khi sửa; L2 áp dụng theo mỗi rating.
Không coi ô thiếu là 0 sao, không tạo toàn bộ ma trận dự đoán. Fold-in giữ nguyên
vector phim, chỉ cập nhật vector user tạm và chỉ phạt L2 vector user đó.
Chưa thêm bias để giữ bản đầu dễ giải thích. Nếu thêm bias, cập nhật contract version.

Config gợi ý (không phải kết quả tối ưu): num_factors=32, num_epochs=20,
learning_rate=0.01, regularization=0.02, random_seed=42,
profile_epochs=30, profile_learning_rate=0.01. Positive integer không nhận bool;
learning rates dương hữu hạn, regularization không âm hữu hạn. Sai config →
InvalidRequestError. Item/user ID map riêng thành index. User không có train history
hoặc item không train support → score legacy `-inf`. Không dùng vector chưa học.

`fit(train_data)` không nhận validation/test. Tuner bên ngoài chọn epoch/config
bằng validation; test chỉ chạy sau khi chốt. Log loss theo epoch có thể thêm ở
implementation nhưng chưa là API bắt buộc. Implementation dùng list và Python
chuẩn, không cần NumPy. NMF/BPR chưa nằm trong registry runtime.

## 5. D: candidates, profile ranking và fallback

```python
RecommendationService.recommend_from_candidates(
    user_id, top_k, model_name, *, candidate_item_ids
) -> list[Recommendation]
ProfileRecommendationService.recommend(
    ratings, top_k, model_name, *, candidate_item_ids=None, fallback_model_name=None
) -> ProfileRecommendationResult
```

Facade profile là API bổ sung trong khung này để C/D review. Profile service nhận
registry ở constructor. Candidate mặc định: item support bởi train của primary,
trừ visible rated items. Explicit candidates từ C: unique/known, không rated trong
visible profile; giữ nguyên pool đó, không lọc lại bằng lịch sử ẩn hoặc loại cold
item trước khi model chấm. Không tự mở rộng pool để đủ K. Catalog và train snapshot
primary/fallback phải khớp; sai → InvalidDataError. Request sai → InvalidRequestError.

D chuẩn bị profile cho primary/fallback một lần, score tất cả candidates, bỏ -inf,
sort score giảm dần rồi ID tăng. Primary trước, chỉ bù phần thiếu bằng Popularity
trên candidates chưa chọn. Không sort chung điểm rating với điểm đếm, không cộng
raw score. Không đủ candidates hoặc fallback không score được thì trả list ngắn.

`recommend_from_candidates` dành cho user trong catalog và model fit; không âm
thầm áp lại candidate policy cũ. Duplicate/unknown IDs gây lỗi; cold known item
được hỏi score và có thể nhận -inf. Không bắt lỗi lập trình rồi coi là cold-start.

Envelope từ C (A/D bàn giao entity chung, không tạo hai bản trùng tên):
```python
ServedRecommendation(recommendation: Recommendation, source: str)
# source = "primary" | "popularity_fallback"
ProfileRecommendationResult(
    items: tuple[ServedRecommendation, ...], top_k: int, candidate_count: int,
    primary_count: int, fallback_count: int, is_complete: bool
)
```

Counts khớp len(items), không item trùng, is_complete=(len(items)==top_k).
Recommendation cũ không thêm field. skip không là rating 0; rated items không gợi
ý lại. Live session ID/TTL/version, question/answer DTO theo mục 13 bản Nhân;
C/D cần chốt ownership và API start/status/answer/finish trước triển khai.

### Service hiện có mở rộng (`RecommendationService`)

Đã triển khai trong `src/cinerec/services/recommendation_service.py` (tương thích ngược với Phase 1):

```python
RecommendationService(models, *, default_fallback: str | None = None)
RecommendationService.list_models() -> tuple[str, ...]
RecommendationService.recommend(
    user_id, top_k, model_name, *, fallback_model: str | None = None
) -> list[Recommendation]
RecommendationService.recommend_hybrid(
    user_id, top_k, weights: Mapping[str, float], *, normalization: str = "minmax"
) -> list[Recommendation]
```

- **Tối ưu nội bộ:** `_TrainIndex` tiền sắp xếp `train_supported_movies` theo `item_id` tăng dần; duyệt ứng viên lazy (không tạo list trung gian) và chọn Top-K bằng `heapq.nlargest` trên `(ranking_score, -item_id, movie)`, chỉ khởi tạo `Recommendation` cho ≤ `top_k` phần tử thắng cuộc. Giữ nguyên thứ tự kiểm tra lỗi và tie-break Phase 1.
- **Fallback cold-start:** Nếu `fallback_model` (hoặc `default_fallback`) khác `model_name`, Service kiểm tra `is_fitted` và khớp catalog (`InvalidDataError` nếu lệch), giữ toàn bộ kết quả model chính ở đầu rồi mới bù phần thiếu bằng model dự phòng (không trộn điểm thô, không trùng `item_id`). Khi không truyền `fallback_model` và `default_fallback=None`, `Evaluator` giữ nguyên đo thuần 1 model.
- **Hybrid blending:** `recommend_hybrid` chuẩn hóa điểm hữu hạn theo `"minmax"` (`(s - s_min) / (s_max - s_min)`, bằng nhau gán `1.0`) hoặc `"rank"` (`1 / (rank + 1)`), tính trung bình có trọng số dương hữu hạn rồi chọn Top-K bằng `heapq.nlargest`. Không cộng điểm thô lệch thang đo.

## 6. C: fixed evaluation và bảo vệ nhãn

C giữ EvaluationPlan + EvaluationTargets riêng. Profile và candidate IDs truyền
cho model/service không chứa test labels. NDCG/Recall vẫn đo quality; coverage
đếm đủ K trong service-eligible cohort; ILD dùng metadata/Jaccard; retention so
hai mean quality cùng cohort, targets, candidates, config và serving policy.
Baseline quality=0 → undefined/null, không ép epsilon để báo tỷ lệ.

profile_sparsity: loại toàn bộ lịch sử target users khỏi background trước fit;
giữ model nền cố định, profile h=0/1/5/15/full chỉ thay phần rating hiện thấy.
Ẩn profile sau khi MF đã học full target history là leakage. Global sparsity là
protocol khác, phải refit mỗi mask. Chạy cả pure và fallback nếu so, báo riêng counts;
không dùng các serving policies khác nhau rồi gọi đó là retention của cùng phương pháp.

Không xóa user zero-history khỏi cohort sau khi chạy. User có relevant test nhưng
list rỗng nhận quality=0. Empty quality cohort/baseline zero/metadata thiếu là status
undefined, JSON null, không NaN. Cohort/subset 1M chọn seed trước khi xem kết quả test.

## 7. Lưu model và luồng cũ

Đã triển khai tại `src/cinerec/services/model_store.py` (export qua `cinerec.services`):

```python
MODEL_ARTIFACT_FORMAT_VERSION = 1
compute_dataset_fingerprint(dataset: InteractionDataset) -> str
ModelArtifact(
    model, model_name, model_params, random_seed, split_fractions,
    trained_at_iso, train_interaction_count, format_version=1,
    split_policy="legacy-random", split_params={}, dataset_fingerprint=""
)
ModelArtifact.from_fitted_model(...) -> ModelArtifact
save_model_artifact(artifact: ModelArtifact, path: Path | str) -> Path
load_model_artifact(path: Path | str) -> ModelArtifact
```

D lưu model đã fit, `format_version`, `model_name`/`model_params`, `dataset_fingerprint` (SHA-256 tất định), `split_policy` + `split_params`, `random_seed` và provenance của train (`trained_at_iso`, `train_interaction_count`). Đọc lại đúng context; không chỉ lưu `random_seed` khi train bằng temporal split. `save_model_artifact` ghi nguyên tử qua file tạm + `fsync` + `os.replace`; `load_model_artifact` kiểm tra schema, `format_version`, `is_fitted` và số lượng interaction (sai hoặc file hỏng → `InvalidDataError`, thiếu file → `OSError`). Chỉ load pickle do nhóm tin cậy tạo; kiểm tra sau unpickle không làm file lạ an toàn.

CLI trong `main.py` hỗ trợ 5 subcommand (`fit`, `recommend`, `evaluate`, `tune`, `compare`) và tự động route cú pháp Phase 1 không có subcommand sang `recommend`. Trong `recommend`, nếu truyền `--load-model`, CLI luôn chạy bằng model đã nạp dù có truyền kèm `--data-dir` hay không (bỏ qua `--data-dir` kèm thông báo ra `stderr`); kiểm tra khớp `--model` nếu được truyền tường minh. Nếu cần fallback sau load, phải nạp/đăng ký model dự phòng qua `--fallback-load-model`; artifact chỉ chứa model chính không tự sinh ra model dự phòng. `default_fallback=None` giữ evaluator cũ đo model thuần. Không cam kết “100% coverage” hoặc “<100ms” trước khi đo.
