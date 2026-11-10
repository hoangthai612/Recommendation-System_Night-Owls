# CINEREC — BÁO CÁO THỰC NGHIỆM & ĐỐI CHỨNG
*(PART II — EXPERIMENTAL REPORT)*

## 3. EVALUATION METRICS AND RESULTS (Độ Đo Đánh Giá & Kết Quả Thực Nghiệm)

### 3.1. Các độ đo đánh giá xếp hạng Top-K (Ranking Metrics)
CineRec tự cài đặt và đánh giá 4 độ đo chất lượng xếp hạng tiêu chuẩn:

1. **Recall@K:** Đo lường tỷ lệ các bộ phim yêu thích của user ở tập Test được hệ thống gợi ý thành công trong danh sách Top-K:
   ```text
   Recall@K(user) = (Số phim đúng trong Top-K) / (Tổng số phim yêu thích ở tập Test của user)
   ```
   *Ý nghĩa:* Thể hiện độ bao phủ (coverage) của hệ thống gợi ý.

2. **Precision@K:** Tỷ lệ các phim được hệ thống gợi ý thực sự là phim user yêu thích:
   ```text
   Precision@K(user) = (Số phim đúng trong Top-K) / K
   ```
   *Ý nghĩa:* Đo lường độ chuẩn xác trên mỗi vị trí đề xuất cho người xem.

3. **NDCG@K (Normalized Discounted Cumulative Gain):** Đánh giá chất lượng thứ tự xếp hạng. Phim trúng xuất hiện ở vị trí càng cao (hạng 1, 2) thì điểm số càng lớn, áp dụng hàm suy giảm logarithm:
   ```text
   DCG@K(user)  = Tổng( 1 / log2(vị_trí + 1) ) cho các phim đúng trong Top-K
   NDCG@K(user) = DCG@K(user) / IDCG@K(user)
   ```
   *Ý nghĩa:* Đánh giá trải nghiệm người dùng thực tế vì người dùng có xu hướng chỉ nhìn vài phim đầu tiên.

4. **MAP@K (Mean Average Precision):** Độ chính xác trung bình có xét đến vị trí của từng phim gợi ý trúng:
   ```text
   AP@K(user) = (1 / min(Tổng_phim_thích, K)) * Tổng( Precision@vị_trí cho các vị trí trúng )
   ```

* **Macro-average:** Tất cả 4 chỉ số trên đều được lấy trung bình Macro trên toàn bộ **571 user hợp lệ**:
  ```text
  Macro_Score = (Tổng điểm của 571 user) / 571
  ```

---

### 3.2. Bảng kết quả thực nghiệm tổng hợp

Dưới đây là toàn bộ kết quả đo lường thực tế thu được từ quá trình chạy benchmark trên tập dữ liệu kiểm thử MovieLens `ml-latest-small` tại các mốc `Top-K` lần lượt là `5, 10, 20`:

| MÔ HÌNH (MODEL) | TOP-K | RECALL@K | NDCG@K | PRECISION@K | MAP@K | FIT TIME (s) | EVAL TIME (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom Popularity** | 5 | **0.0797** | **0.1129** | **0.0872** | **0.0727** | 0.006 | 6.337 |
| **Custom Popularity** | 10 | **0.1126** | **0.1155** | **0.0673** | **0.0655** | 0.006 | 6.471 |
| **Custom Popularity** | 20 | **0.1692** | **0.1287** | **0.0514** | **0.0652** | 0.006 | 6.908 |
| **Custom ItemKNN (k=20)** | 5 | 0.0063 | 0.0096 | 0.0081 | 0.0053 | 7.154 | 13.401 |
| **Custom ItemKNN (k=20)** | 10 | 0.0125 | 0.0102 | 0.0061 | 0.0045 | 7.154 | 13.603 |
| **Custom ItemKNN (k=20)** | 20 | 0.0305 | 0.0165 | 0.0079 | 0.0053 | 7.154 | 13.259 |
| **Cornac MostPop** | 5 | **0.0812** | **0.1116** | **0.0848** | **0.0710** | 0.123 | 8.844 |
| **Cornac MostPop** | 10 | **0.1235** | **0.1183** | **0.0685** | **0.0655** | 0.123 | 8.302 |
| **Cornac MostPop** | 20 | **0.1708** | **0.1277** | **0.0496** | **0.0641** | 0.123 | 9.249 |
| **Cornac ItemKNN (k=20)** | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.539 | 47.755 |
| **Cornac ItemKNN (k=20)** | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.539 | 49.067 |
| **Cornac ItemKNN (k=20)** | 20 | 0.0001 | 0.0001 | 0.0002 | 0.0000 | 1.539 | 53.557 |
| **Cornac MF** | 5 | 0.0164 | 0.0167 | 0.0158 | 0.0082 | 0.180 | 13.588 |
| **Cornac MF** | 10 | 0.0217 | 0.0183 | 0.0137 | 0.0074 | 0.180 | 13.275 |
| **Cornac MF** | 20 | 0.0356 | 0.0225 | 0.0123 | 0.0075 | 0.180 | 13.460 |

---
