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

## Quy tắc hiện hành và đề xuất cần nhóm duyệt

1. A load `ratings.csv` và `movies.csv` thành `InteractionDataset`; không cần tags/links cho collaborative filtering cơ bản.
2. **ĐỀ XUẤT — CẦN DUYỆT:** Một phim chỉ là ứng viên nếu có ít nhất một interaction **train**. Service hiện đã loại phim user đánh giá trong train và bỏ score `-inf`.
3. **ĐỀ XUẤT — CẦN DUYỆT:** C loại các phim test relevant nhưng không có rating train khỏi `relevant_items`, báo cáo số lượng cold item và user bị loại. Benchmark chính chỉ xét user có lịch sử train; adapter Cornac dùng cùng Service và metrics.
4. **ĐÃ CHỐT:** Tỷ lệ train/validation/test 80/10/10; mã đã đổi mặc định tương ứng. **ĐỀ XUẤT — CẦN DUYỆT:** cách chia theo user với seed 42 và làm tròn mỗi user; chưa chạy thí nghiệm chính thức trước khi chốt cách chia. Giữ ngưỡng relevant (`rating >= 4.0`), `top_k` và `num_neighbors` nhất quán giữa model và Cornac. Không đem model fit trên small đi chấm trên tập lớn.

## Khi muốn thử tập lớn hơn

Giữ **hợp đồng logic** (`user_id`, `item_id`, `rating`, `timestamp`, `InteractionDataset`, `fit/score/recommend/evaluate`) nhưng chạy thử tải và bộ nhớ trước khi đổi dữ liệu chính. `ml-latest-small` đã có 9.742 phim; ma trận similarity dày cho mọi cặp phim tốn khoảng 760 MB riêng các số `float64`. ItemKNN nên lưu ma trận rating thưa, chỉ tính/lưu hàng xóm cần thiết, tránh tạo ma trận dày. Service và Evaluator hiện duyệt catalog theo user; đo thời gian trước khi tăng quy mô. `InteractionDataset` đang giữ mỗi rating thành một object Python; 20–32 triệu rating có thể cần cách lưu gọn hơn mà vẫn giữ API bên ngoài.

- Bước thử vừa phải: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) là tập benchmark ổn định, khoảng 1 triệu rating. Định dạng `.dat` với dấu phân cách `::`, nên A cần loader khác nhưng model/service/evaluator giữ nguyên hợp đồng.
- Nếu muốn giữ schema CSV: [MovieLens 20M](https://grouplens.org/datasets/movielens/20m/) hoặc [25M](https://grouplens.org/datasets/movielens/25m/) là benchmark ổn định; [32M](https://grouplens.org/datasets/movielens/32m/) còn lớn hơn. Đây là bước nhảy rất lớn so với 100.836 rating, chỉ thử sau khi hệ thống nhỏ đã đúng và đã đo bộ nhớ/thời gian.
- Có thể lấy một tập con xác định bằng seed từ một bản MovieLens CSV lớn để kiểm tra đường mở rộng, nhưng báo cáo rõ đó là **subset tự tạo**, không gọi là kết quả benchmark chính thức. Khi đổi dataset, chạy lại split, fit, tune, test và Cornac trên cùng bản mới; không so trực tiếp metric giữa hai dataset như thể cùng một thí nghiệm.

Khuyến nghị cho tiến độ 30 ngày: dùng chính `ml-latest-small` để hoàn thành kiến trúc, test và đối chứng trước; chỉ tăng quy mô nếu còn thời gian sau khi đã có kết quả chạy xuyên suốt.
