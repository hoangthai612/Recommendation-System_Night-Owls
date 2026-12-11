# Bàn giao MF và fold-in

Ngày kiểm tra: 07/12/2026. Phần MF dùng Python chuẩn, không thêm dependency.
Đây là bàn giao implementation/API và kiểm thử; chưa phải kết luận chất lượng đã tối ưu.

## Đã hiện thực

- Export `MatrixFactorizationRecommender` từ `cinerec.models`.
- Giữ `fit(train_data) -> None`, `score(user_id, item_id) -> float` qua Base.
- Nén ID chỉ trên các user/phim có interaction train; khởi tạo vector nhỏ.
- SGD dùng rating đã quan sát, regularization L2 và các giá trị cũ khi cập nhật.
- `prepare_profile(ratings)` học một vector user cục bộ, giữ nguyên vector phim.
- `score_profile(ratings, item_id)` là API tương thích cho một lần chấm.
- Profile được chuẩn bị có `score(item_id)` và property `fit_revision`.
- Base có property `fit_revision`, tăng mỗi lần fit attempt, kể cả lỗi.
- Validate profile, xử lý cold-start và phát hiện NaN/inf khi train/chấm/fold-in.

## Công thức thống nhất

```text
prediction(u,i) = dot(user_vector[u], movie_vector[i])
error = observed_rating - prediction

loss cho một rating = error^2 / 2
    + regularization * (norm(user_vector)^2 + norm(movie_vector)^2) / 2

user_factor_new = user_factor_old
    + learning_rate * (error * movie_factor_old - regularization * user_factor_old)
movie_factor_new = movie_factor_old
    + learning_rate * (error * user_factor_old - regularization * movie_factor_old)
```

Đây là phạt theo từng rating; user/phim xuất hiện nhiều nhận nhiều cập nhật phạt.
Không đồng nhất với mục tiêu chỉ phạt mỗi vector một lần toàn dataset.
Fold-in dùng cùng nửa bình phương sai số, chỉ cập nhật/phạt vector user mới.
Không reuse vector user đã học từ lịch sử ẩn. Không có bias hoặc clipping.

## Cách gọi cho C/D

```python
from cinerec.models import MatrixFactorizationRecommender
from cinerec.services import RecommendationService

model = MatrixFactorizationRecommender(
    num_factors=32, num_epochs=20, learning_rate=0.01,
    regularization=0.02, random_seed=42,
    profile_epochs=30, profile_learning_rate=0.01,
)
model.fit(train_data)
service = RecommendationService({'mf': model})
recommendations = service.recommend(user_id, 10, 'mf')

# Nhận profile đang thấy, không chứa test labels.
prepared = model.prepare_profile(ratings)  # ratings: {item_id: rating}
for candidate_id in candidate_item_ids:
    score = prepared.score(candidate_id)
```

Registry key `mf` ở ví dụ do caller đăng ký. CLI cũ chưa tự thêm lựa chọn MF.
Chỉ prepare một lần cho mỗi profile, rồi score nhiều candidate. Khi có rating mới,
prepare lại. `score_profile` tự fold-in mỗi lần gọi; không dùng trong vòng lặp
chấm hàng nghìn phim. Mỗi phiên giữ prepared riêng; không lưu vào model cộng đồng.

Service chịu trách nhiệm lọc phim đã chấm, giữ explicit candidate pool, bỏ -inf,
sort score giảm dần/ID tăng và chọn Top-K. Model không tự chọn candidate/fallback.

## Quy tắc đầu vào và lỗi

| Trường hợp | Kết quả |
| --- | --- |
| Gọi trước khi fit thành công | ModelNotFittedError |
| ID user/item ngoài catalog qua score | UnknownUserError / UnknownItemError |
| User hoặc phim known nhưng không có rating train | -inf |
| Profile không phải Mapping, rating sai kiểu/bool/NaN/inf/không dương | InvalidDataError |
| Profile chứa item ID ngoài catalog | UnknownItemError |
| Profile rỗng hoặc chỉ có phim không train support | Prepared scorer trả -inf cho item hợp lệ |
| Profile gồm cả support và unsupported items | Kiểm tra tất cả; chỉ học từ support items |
| Prepared được dùng sau fit thành công lần mới | InvalidRequestError, cần prepare lại |
| Prepared được dùng sau lần fit lỗi | ModelNotFittedError |
| Train/fold-in/dự đoán bị tràn số | InvalidDataError |

Mapping được copy, canonical sort; cùng dữ liệu/config/seed cho cùng kết quả trên
cùng môi trường. Các vector user chuẩn bị được giữ bằng tuple. Thay mapping gốc
hoặc tạo profile khác không đổi profile trước. Chỉ refit ở ngoài các request đang
phục vụ; revision guard không thay thế cơ chế đồng bộ khi triển khai concurrent refit.

## Kiểm thử đã chạy

```powershell
$env:PYTHONPATH = 'src'
python -m unittest tests.test_matrix_factorization -v
python -m unittest discover -s tests -q
```

- 20 test MF mới: đạt.
- Toàn bộ 116 test (96 cũ + 20 mới): đạt ngày 07/12/2026.
- Có đối chiếu một bước SGD/fold-in với phép tính độc lập từ giá trị cũ.
- Có kiểm tra profile độc lập, không mutate model, stale revision cả khi refit lỗi,
  cold-start/unknown/input lỗi, pickle round-trip, Service và Evaluator cũ.
- Smoke trên ml-latest-small, 81.200 train ratings, 8 factors, 2 epochs: fit thành
  công, trả 10 phim cho user 1, fold-in từ 5 rating chấm được các candidate hữu hạn.
  Có gọi evaluator trên validation của user 1..10; không đọc test để học/chọn config.

Smoke chỉ xác nhận đường chạy thật. Cấu hình chưa tune; thời gian đo phụ thuộc máy
và không phải cam kết latency. Chưa benchmark/tune full 1M hoặc đánh giá lợi ích
fold-in trước/sau trên fixed protocol của C.

## Phần ngoài thay đổi này

- Thuật toán học neighbor ItemKNN giữ nguyên; profile API và neighbor accessor đã hoàn thiện.
  Xem [ITEMKNN_HANDOFF.md](ITEMKNN_HANDOFF.md).
- Popularity đã bổ sung profile API và 5 tests; tổng suite 121 tests đạt ngày 09/12/2026.
- Demo Streamlit local đã có; xem [STREAMLIT_DEMO.md](../STREAMLIT_DEMO.md).
- Không thay Service, CLI, evaluator, loader, split hoặc thêm NMF.
- Đã tích hợp Data Layer từ feature/phase2-data tại a2396d9 của Khoa.
- Smoke MovieLens 1M ngày 09/12/2026: 6.040 users, 3.883 phim, 1.000.209 ratings;
  split seed 42 có 805.443 train, 97.383 validation, 97.383 test. MF 8 factors,
  2 epochs fit thành công, Top-10 và fold-in từ 5 rating hữu hạn. Chưa tune chất lượng.
- Suite sau merge: 134 tests chạy, 133 đạt, 1 skip vì test tìm dataset 1M trong
  data/ml-1m; đã kiểm tra thủ công trên E:\ml-1m\ml-1m như mô tả bên trên.
- C/D có thể tích hợp qua public APIs ở trên.
- Các docs/API của phase 2 khác vẫn là đề xuất của nhóm; tài liệu này xác nhận phần MF.
