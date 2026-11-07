# CineRec — Phân công công việc

Tài liệu này ghi rõ mỗi người phụ trách file nào, cần làm gì và bàn giao gì.
Đọc cùng [README dự án](../README.md) trước khi bắt đầu.

## Tình trạng bộ khung

- Dataset hiện chọn: MovieLens `ml-latest-small`.
- Tỷ lệ train/validation/test mặc định **80/10/10** đã chốt.
- Split theo user với `random_seed=42` đã chốt. Số validation/test của
  từng user được làm tròn xuống; phần còn lại là train.
- Candidate policy đã chốt: item phải xuất hiện trong train và user chưa
  tương tác với item đó trong train.
- Loader, splitter, Popularity, ItemKNN, Recall@K, NDCG@K, Evaluator,
  CLI và Cornac benchmark chưa hoàn thiện. Các phần đó đang báo
  `NotImplementedError`.
- Bộ khung hiện có 24 tests: 20 đạt, 4 skip cho chức năng chưa làm.
  Fake model trong tests chỉ dùng để kiểm tra API và hành vi chung,
  không dùng làm kết quả thuật toán.

Đọc `docs/module_contracts.md` trước khi sửa public API.
`docs/architecture.md` chứa UML; mỗi người cập nhật phần của mình.

## Bắt đầu ở đâu?

1. Đọc tài liệu này để biết file mình phụ trách và phần cần bàn giao.
2. Đọc `docs/module_contracts.md` để nắm tên lớp, hàm, tham số và kiểu
   dữ liệu chung. Trao đổi với nhóm trước khi đổi public API.
3. Đọc `docs/architecture.md` để nắm sơ đồ tổng thể và UML của từng phần.

Để xem UML dạng hình, mở `docs/architecture.md` trên GitHub hoặc mở
Markdown Preview trong VS Code bằng `Ctrl + Shift + V`. Nếu preview
không hỗ trợ Mermaid, cài extension hỗ trợ Mermaid rồi mở lại preview.
Mermaid source của bộ khung chưa được xác minh render bằng công cụ.

- A cập nhật UML của Data Layer.
- B cập nhật UML của Model Layer.
- C cập nhật UML của Evaluation Layer.
- D cập nhật UML của Service Layer và ghép sơ đồ tổng thể.

## Luồng dữ liệu chung

```text
ratings.csv + movies.csv
  → MovieLensRepository.load()
  → InteractionDataset
  → split_interactions() → DatasetSplits(train, validation, test)
  → BaseRecommender.fit(train)
  → RecommendationService.recommend(user_id, top_k, model_name)
  → Evaluator.evaluate(model, test, metrics, top_k)
```

Model chỉ fit bằng train. Validation dùng để chọn cấu hình.
Test chỉ dùng để báo cáo kết quả cuối, không dùng để fit, tune hoặc tạo score.
Cornac dùng cùng split, candidate policy và metrics với model tự viết.

## A — Data Layer và điều phối

### File của A

- `src/cinerec/entities/user.py`
  - Giữ `User(user_id)` và kiểm tra ID hợp lệ.
- `src/cinerec/entities/movie.py`
  - Giữ `Movie(item_id, title)` và kiểm tra title.
- `src/cinerec/entities/interaction.py`
  - Giữ `Interaction(user_id, item_id, rating, timestamp)`.
- `src/cinerec/data/dataset.py`
  - Giữ `InteractionDataset` và `DatasetSplits` bất biến.
  - Kiểm tra ID tham chiếu, cặp user–item lặp và split chồng nhau.
- `src/cinerec/data/repository.py`
  - Giữ interface `DataRepository.load()`.
- `src/cinerec/data/movielens_loader.py`
  - Hoàn thiện `MovieLensRepository.load()`.
  - Đọc `ratings.csv` và `movies.csv` bằng `csv.DictReader`, UTF-8.
  - Chuyển `userId` → `user_id`, `movieId` → `item_id`.
  - Báo lỗi file thiếu, header sai, dòng sai kiểu, ID lạ hoặc cặp lặp.
  - Chưa cần đọc `tags.csv` hay `links.csv`.
- `src/cinerec/data/splitter.py`
  - Hoàn thiện `split_interactions(...) -> DatasetSplits` theo quy tắc
    split đã chốt trong `docs/module_contracts.md`.
  - Giữ mặc định 80/10/10 và seed 42.
  - Một cặp user–item chỉ nằm trong một partition.
  - User có holdout phải còn ít nhất một interaction trong train.
- `tests/test_data.py`
  - Test CSV có title chứa dấu phẩy, rating 0.5, file/header/dòng lỗi.
  - Test ID lạ, cặp lặp, split disjoint và deterministic.
  - Bỏ skip của splitter khi có implementation thật.
- Phần A trong `docs/architecture.md`
  - Cập nhật UML khi Data Layer thay đổi.

**Bàn giao:** `InteractionDataset` load được từ `ml-latest-small`,
`DatasetSplits` dùng được và mô tả rõ seed/cách split.
C dùng lại chính ba partition này cho Cornac, không tự split lần hai.

**Hoàn thành:** loader chạy trên CSV thật; split có test ca đúng và ca lỗi;
mọi interaction tham chiếu catalog hợp lệ; dữ liệu không leakage.

## B — Recommendation Model

### File của B

- `src/cinerec/models/base_recommender.py`
  - Giữ `fit(train_data)`, `score(user_id, item_id)`, `is_fitted`
    và `training_data` theo API chung.
  - Model B cài `_train` và `_get_score`; Base giữ cầu nối `_fit_impl` và `_score_impl` cho adapter/test dùng tên cũ của C/D.
- `src/cinerec/models/popularity.py`
  - Tự tính popularity chỉ từ train.
  - Ghi rõ công thức ranking score và xử lý cold-start.
- `src/cinerec/models/item_knn.py`
  - Tự lập mapping ID → index và cấu trúc dữ liệu nội bộ.
  - Tính similarity, láng giềng và score từ train.
  - Dùng `num_neighbors` cho số láng giềng; không dùng nó làm `top_k`.
  - Tránh ma trận similarity dày nếu bộ nhớ quá lớn.
- `tests/test_models.py`
  - Test score với ví dụ nhỏ tính tay.
  - Test trước/sau fit, refit lỗi, unknown ID, cold-start.
  - Test `-inf`, NaN/+inf và `num_neighbors` sai.
  - Bỏ skip thuật toán khi đã có implementation thật.
- Phần B trong `docs/architecture.md`
  - Cập nhật UML model và các quan hệ kế thừa.

`score()` trả **ranking score**: điểm cao hơn được xếp trước.
Điểm không cần cùng thang giữa Popularity và ItemKNN.
`-inf` nghĩa là model không xếp hạng được item; Service sẽ bỏ item đó.
Cornac không được dùng trong `src/cinerec/models/`.

**Bàn giao:** hai model gọi được qua `BaseRecommender`, có tests thực
và ghi rõ công thức score/cold-start để C và D dùng đúng.

Matrix Factorization là phần mở rộng nếu hai model chính đã hoàn thành
và được đánh giá; không thay thế Popularity hoặc ItemKNN.

**Hoàn thành:** giải thích được cách tính một score, kiểm tra được
một ca lỗi và dùng được model qua cùng Service/Evaluator.

## C — Evaluation Layer và Cornac benchmark

### File của C

- `src/cinerec/evaluation/metrics.py`
  - Tự viết `RecallAtK.compute()` và `NDCGAtK.compute()`.
  - Đầu vào: `relevant_items`, `ranked_items`, `top_k`.
  - Kiểm tra công thức bằng ví dụ tính tay.
- `src/cinerec/evaluation/evaluator.py`
  - Hoàn thiện `Evaluator.evaluate(...) -> dict[str, float]`.
  - Dùng `RecommendationService` để lấy ranking và candidate policy chung.
  - Chỉ dùng test để xác định relevant items sau khi có ranking.
  - Tính macro average trên user hợp lệ.
- `benchmarks/cornac_benchmark.py`
  - Viết adapter Cornac ở ngoài `src/cinerec/models/`.
  - Cho adapter đi qua cùng Evaluator, Service và metrics.
  - Train trên train, chọn cấu hình bằng validation, đánh giá trên test.
- `tests/test_evaluation.py`
  - Test Recall/NDCG với đáp án tính tay.
  - Test user không có relevant eligible, cold item và train seen.
  - Test `top_k` lớn hơn số ứng viên và các input không hợp lệ.
  - Bỏ skip đúng phần đã hiện thực.
- `experiments/`
  - Ghi seed, tham số, phiên bản thư viện, số user/item bị loại,
    thời gian chạy và bảng so sánh self-written vs Cornac.
- Phần C trong `docs/architecture.md`
  - Cập nhật UML Evaluation Layer.

**Benchmark policy đã chốt:** user cần có lịch sử train;
relevant positive là rating test `>= 4.0` thuộc candidate set.
User không còn relevant item hợp lệ được bỏ khỏi mẫu số và phải được đếm.
Giữ API `evaluate()` trả `dict[str, float]`; số loại trừ ghi riêng
trong Experimental Report.

**Bàn giao:** test metrics tính tay, protocol Cornac dùng cùng split,
bảng kết quả có cấu hình và số mẫu. C có thể viết metrics/Evaluator
bằng `tests/sample_data.py` và `FixedRecommender` trước khi có model thật.

## D — Service, CLI và integration

### File của D

- `src/cinerec/services/recommendation_service.py`
  - Giữ `recommend(user_id, top_k, model_name)` trả
    `list[Recommendation]`.
  - Kiểm tra ID, `top_k`, model name và trạng thái fitted.
  - Lọc item không có rating train và item user đã tương tác trong train.
  - Sắp score giảm dần; hòa điểm thì `item_id` tăng.
  - Giữ candidate policy đã chốt; nếu thay đổi, cập nhật tests/docs
    và review cùng các module liên quan.
- `src/cinerec/entities/recommendation.py`
  - Giữ `Recommendation(movie, ranking_score)` bất biến.
- `main.py`
  - Viết CLI nhận dataset path, `user_id`, `top_k`, `model_name`.
  - Gọi loader → split → fit → Service; in ID, title và score.
  - Báo lỗi dễ hiểu; không đặt thuật toán trong CLI.
- `tests/test_services.py`
  - Test Top-K, train seen, train-supported item, tie-break và `-inf`.
  - Test unknown user/model, input sai, model chưa fit, cold user.
  - Thêm integration test nhỏ khi loader và model thật sẵn sàng.
- Phần D và sơ đồ tổng thể trong `docs/architecture.md`
  - Ghép UML chung sau khi A/B/C cập nhật phần của họ.

**Bàn giao:** CLI có lệnh chạy ngắn, service tests đạt và một đường
chạy end-to-end. Có thể dùng `FixedRecommender` để kiểm tra Service/CLI
trước khi model thật hoàn tất.

## File dùng chung

- `docs/module_contracts.md`: nơi ghi API chung. Khi muốn đổi API,
  nêu rõ tên hàm, tham số, kiểu trả về trước/sau và phần bị ảnh hưởng.
- `docs/architecture.md`: mỗi người sửa UML module mình; D ghép chung.
  Mermaid source hiện chưa được xác minh render trên GitHub.
- `tests/sample_data.py`: fixture dùng chung; không đổi ID/rating đang
  được test khác dùng nếu chưa báo nhóm.
- `src/cinerec/exceptions.py`: thêm exception khi có tình huống rõ ràng
  và có test đi kèm.
- `pyproject.toml`, `__init__.py`, `README.md`: cập nhật trong cùng PR
  với thay đổi import, dependency hoặc hướng dẫn liên quan.

A/B/C/D phát triển song song theo API chung. A làm dữ liệu,
B làm model, C dùng fake model để viết evaluation, D dùng fake model
để kiểm service và CLI. Khi các module xong, cả nhóm cùng chạy
load → split → fit → recommend → evaluate và sửa lỗi tích hợp.

## Chạy test

Từ thư mục `CineRec/`, dùng Python 3.10+:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m compileall -q src tests main.py benchmarks
```

Mỗi người thêm test thật trước khi bỏ skip của module mình.
Không thêm test `pass` để tạo cảm giác hoàn thành.

## Quy trình Git

Mỗi người làm trên nhánh của mình: `feature/data`, `feature/models`,
`feature/evaluation`, `feature/services`. Tạo PR vào `develop` và nhờ
ít nhất một người khác review. Không sửa trực tiếp `develop`.

Mỗi thành viên cần hiểu luồng qua bốn layer và giải thích, sửa được
code trong phần mình. Nhóm tự thống nhất thời gian thực hiện.
