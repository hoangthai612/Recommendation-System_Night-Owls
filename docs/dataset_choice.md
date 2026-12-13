# Dataset khởi đầu: MovieLens `ml-latest-small`

Đã kiểm trực tiếp ZIP nhóm cung cấp ngày 13/10/2026. Đây là lựa chọn hợp lý cho vòng phát triển và kiểm thử đầu tiên: quy mô rating gần MovieLens 100K nhưng định dạng CSV rõ ràng, đủ user và phim để thử Popularity, ItemKNN, Recall@K, NDCG@K. [README chính thức của GroupLens](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html) xác nhận ý nghĩa các cột và nói đây là tập **development** có thể thay đổi theo bản tải về.

| File | Số dòng dữ liệu | Cột | Dùng trong bản đầu |
|---|---:|---|---|
| `ratings.csv` | 100.836 | `userId,movieId,rating,timestamp` | Có: tạo `User` và `Interaction`. |
| `movies.csv` | 9.742 | `movieId,title,genres` | Có: tạo catalog `Movie`; chưa dùng genres. |
| `tags.csv` | 3.683 | `userId,movieId,tag,timestamp` | Chưa cần. |
| `links.csv` | 9.742 | `movieId,imdbId,tmdbId` | Chưa cần. |

Kiểm tra cục bộ: 610 user có rating; 9.724 phim có rating; không có cặp `(userId,movieId)` lặp và không có rating trỏ tới phim ngoài `movies.csv`. Có **18 phim trong catalog chưa có rating**. Rating là các mức 0.5–5.0. ID phim không liên tục (`max movieId = 193609`), vì thế ItemKNN phải lập ánh xạ ID → chỉ số ma trận nội bộ, không lấy `movieId` làm chỉ số mảng trực tiếp. `timestamp` là Unix giây; không dùng nó làm tín hiệu huấn luyện nếu đã chọn split ngẫu nhiên. CSV UTF-8 và title có thể chứa dấu phẩy trong dấu ngoặc kép.

SHA-256 của đúng file ZIP nhóm gửi: `696D65A3DFCEAC7C45750AD32DF2C259311949EFEC81F0F144FDFB91EBC9E436`. Ghi tên phiên bản và hash này trong báo cáo để thí nghiệm lặp lại được. Không đưa dataset vào repository/ZIP mã nguồn; đọc điều kiện sử dụng trong README của dataset.

## Quy tắc đã chốt

1. A load `ratings.csv` và `movies.csv` thành `InteractionDataset`; không cần tags/links cho collaborative filtering cơ bản.
2. **ĐÃ CHỐT:** Một phim chỉ là ứng viên nếu có ít nhất một interaction **train** và user chưa tương tác với phim đó trong train. Service bỏ score `-inf` khỏi ranking; tập ứng viên được xác định trước khi gọi `score()`.
3. **ĐÃ CHỐT:** Relevant positive là rating test `>= 4.0` thuộc tập ứng viên. C báo cáo số cold positive và user bị loại; benchmark chính chỉ xét user có lịch sử train và ít nhất một relevant eligible. Adapter Cornac dùng cùng Service và metrics.
4. **ĐÃ CHỐT:** Split theo user với seed 42, tỷ lệ mặc định train/validation/test 80/10/10. Với mỗi user, làm tròn xuống số validation/test; phần còn lại là train. Chi tiết thứ tự xáo trộn và xử lý user ít rating ở [module_contracts.md](module_contracts.md). Không đem model fit trên small đi chấm trên tập lớn.

## Khi muốn thử tập lớn hơn

Giữ **API và tên dữ liệu** (`user_id`, `item_id`, `rating`, `timestamp`, `InteractionDataset`, `fit/score/recommend/evaluate`) nhưng chạy thử tải và bộ nhớ trước khi đổi dữ liệu chính. `ml-latest-small` đã có 9.742 phim; ma trận similarity dày cho mọi cặp phim tốn khoảng 760 MB riêng các số `float64`. ItemKNN nên lưu ma trận rating thưa, chỉ tính/lưu hàng xóm cần thiết, tránh tạo ma trận dày. Service và Evaluator hiện duyệt catalog theo user; đo thời gian trước khi tăng quy mô. `InteractionDataset` đang giữ mỗi rating thành một object Python; 20–32 triệu rating có thể cần cách lưu gọn hơn mà vẫn giữ API bên ngoài.

- Bước thử vừa phải: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) là tập benchmark ổn định, khoảng 1 triệu rating. Định dạng `.dat` với dấu phân cách `::`, nên A cần loader khác nhưng model/service/evaluator giữ nguyên API.
- Nếu muốn giữ schema CSV: [MovieLens 20M](https://grouplens.org/datasets/movielens/20m/) hoặc [25M](https://grouplens.org/datasets/movielens/25m/) là benchmark ổn định; [32M](https://grouplens.org/datasets/movielens/32m/) còn lớn hơn. Đây là bước nhảy rất lớn so với 100.836 rating, chỉ thử sau khi hệ thống nhỏ đã đúng và đã đo bộ nhớ/thời gian.
- Có thể lấy một tập con xác định bằng seed từ một bản MovieLens CSV lớn để kiểm tra đường mở rộng, nhưng báo cáo rõ đó là **subset tự tạo**, không gọi là kết quả benchmark chính thức. Khi đổi dataset, chạy lại split, fit, tune, test và Cornac trên cùng bản mới; không so trực tiếp metric giữa hai dataset như thể cùng một thí nghiệm.

Nên dùng `ml-latest-small` để hoàn thành kiến trúc, tests và đối chứng trước; chỉ tăng quy mô sau khi đã có kết quả chạy xuyên suốt và đo được bộ nhớ/thời gian.

## Dataset mở rộng Phase 2: MovieLens `ml-1m`

Đã tích hợp loader `.dat` (`MovieLens1MRepository`) và bộ nhận diện định dạng `create_repository(data_dir, dataset_format="auto")` cho [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/). Định dạng dùng dấu phân cách hai ký tự `::`, không có dòng header, mở `movies.dat` bằng `latin-1`.

| File | Số dòng dữ liệu | Dung lượng (bytes) | Định dạng | Dùng trong Phase 2 |
| --- | ---: | ---: | --- | --- |
| `movies.dat` | 3.883 | 171.308 | `movieId::title::genres` (`latin-1`, không header) | Có: tạo catalog `Movie` và sidecar `MovieMetadata`. |
| `ratings.dat` | 1.000.209 | 24.594.131 | `userId::movieId::rating::timestamp` (không header) | Có: tạo `User` và `Interaction`. |
| `users.dat` | 6.040 | 134.368 | `UserID::Gender::Age::Occupation::Zip-code` | Chưa dùng: giữ hợp đồng trích xuất `User` từ `ratings.dat`. |

Kiểm tra cục bộ trên `data/ml-1m/` (`test_real_ml1m_integration`): `6.040` user có rating; `3.883` phim trong catalog (`3.706` phim có rating và **`177` phim cold** giữ nguyên trong catalog); `1.000.209` rating thuộc tập mức nguyên `{1.0, 2.0, 3.0, 4.0, 5.0}`, độ thưa khoảng `95,74%`; `0` phim thiếu genre và giữ nguyên nhãn gốc như `"Children's"`; hỗ trợ tiêu đề ISO-8859-1 như `73::Misérables, Les (1995)`.

Mã băm **SHA-256** tính trực tiếp từ các tệp nguồn cục bộ `data/ml-1m/`:
- `movies.dat`: `0140FC2356357C1A851D0F52E893A1E4D3696DF632C4141CEA8D5BC3D621F0B9`
- `ratings.dat`: `506D64CA44484487C11DC2D9A28DE5C54948213E6B96285E298AFE28D6EA4E0F`
