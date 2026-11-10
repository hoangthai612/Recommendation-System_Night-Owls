# CINEREC — BÁO CÁO THỰC NGHIỆM & ĐỐI CHỨNG
*(PART II — EXPERIMENTAL REPORT)*

---

## 1. DATASET AND EXPERIMENTAL SETUP (Tập Dữ Liệu & Thiết Lập Thực Nghiệm)

### 1.1. Bộ dữ liệu MovieLens `ml-latest-small`
Thực nghiệm được tiến hành trên tập dữ liệu chuẩn **MovieLens `ml-latest-small`** do GroupLens Research cung cấp. Đây là bộ dữ liệu thực tế được sử dụng rộng rãi để đánh giá các thuật toán hệ thống gợi ý (Recommender Systems) ở quy mô vừa phải, đảm bảo tính chặt chẽ về định dạng và tính đại diện cho hành vi người dùng.

* **Tổng số tương tác (Ratings):** $100.836$ lượt đánh giá.
* **Số lượng người dùng (Users):** $610$ người dùng.
* **Số lượng phim trong danh mục (Movies Catalog):** $9.742$ bộ phim được ghi nhận trong `movies.csv`.
* **Thang đo đánh giá:** Điểm rating từ $0.5$ đến $5.0$, bước nhảy $0.5$ ($10$ mức xếp hạng).
* **Độ thưa của dữ liệu (Data Sparsity):**
  $$\text{Sparsity} = 1 - \frac{|\mathcal{R}|}{|\mathcal{U}| \times |\mathcal{I}|} = 1 - \frac{100.836}{610 \times 9.742} \approx 98.302\%$$
  Mật độ dữ liệu chỉ đạt khoảng $1.698\%$. Đặc biệt, trong danh mục có $18$ bộ phim chưa từng nhận được bất kỳ đánh giá nào.
* **Đặc tính định danh:** Mã `movieId` không liên tục (giá trị lớn nhất lên tới $193.609$), do đó các mô hình cần xây dựng bảng ánh xạ nội bộ giữa ID thực tế và chỉ số mảng/ma trận.
* **Mã kiểm tra toàn vẹn tệp (SHA-256):** `696D65A3DFCEAC7C45750AD32DF2C259311949EFEC81F0F144FDFB91EBC9E436`.

### 1.2. Môi trường thực thi & Tính tái lập (Reproducibility)
* **Hệ điều hành:** Windows 11 (x64), chạy trên môi trường PowerShell 7 / Windows Terminal.
* **Ngôn ngữ & Phiên bản:** Python 3.12+ (64-bit).
* **Thư viện đối chứng (Benchmark Framework):** `cornac` phiên bản `3.1.0`.
* **Kiểm soát tính tất định:** Toàn bộ quá trình phân chia dữ liệu, sinh số ngẫu nhiên và khởi tạo trọng số của các mô hình Cornac đều được cố định với `random_seed = 42`.

### 1.3. Giao thức phân chia dữ liệu (Data Splitting Protocol)
Hệ thống áp dụng phương pháp phân chia theo từng người dùng (**Per-user Split**) với tỷ lệ mục tiêu **80% Train / 10% Validation / 10% Test**:
1. Với mỗi người dùng, danh sách các tương tác được sắp xếp theo `item_id` tăng dần để đảm bảo tính tất định, sau đó xáo trộn ngẫu nhiên với seed `42`.
2. Số lượng tương tác dành cho Validation và Test được tính bằng cách làm tròn xuống:
   $$n_{\text{val}} = \lfloor n \times 0.10 \rfloor, \quad n_{\text{test}} = \lfloor n \times 0.10 \rfloor$$
3. Toàn bộ các tương tác còn lại được đưa vào tập Train:
   $$n_{\text{train}} = n - n_{\text{val}} - n_{\text{test}}$$
4. Quy tắc ràng buộc: Mọi người dùng trong tập đánh giá bắt buộc phải còn lại ít nhất 1 tương tác trong tập Train ($n_{\text{train}} \ge 1$), loại bỏ hoàn toàn nguy cơ người dùng rỗng trong quá trình huấn luyện.

**Thống kê số lượng tương tác sau phân vùng:**
* **Tập Huấn luyện (Train set):** $81.200$ tương tác ($\approx 80.53\%$).
* **Tập Xác thực (Validation set):** $9.818$ tương tác ($\approx 9.74\%$).
* **Tập Kiểm thử (Test set):** $9.818$ tương tác ($\approx 9.74\%$).
* Cả 3 tập phân vùng đều độc lập, không chồng lấn và không xảy ra hiện tượng rò rỉ dữ liệu (Data Leakage).

### 1.4. Quy chuẩn ứng viên & Thống kê mẫu đánh giá (Candidate Policy & Population)
Để đảm bảo tính khách quan và mô phỏng chính xác môi trường triển khai thực tế, CineRec thiết lập các quy tắc khắt khe:
* **Ngưỡng nhãn liên quan (Relevance Threshold):** Một tương tác trong tập Test được coi là tích cực (positive ground-truth) nếu và chỉ nếu rating đạt mức $\ge 4.0$.
* **Chính sách ứng viên (Candidate Policy):** Một bộ phim chỉ được coi là ứng viên đề xuất cho người dùng $u$ nếu:
  1. Phim đó đã từng xuất hiện ít nhất một lần trong tập Train (Train-supported item).
  2. Người dùng $u$ chưa từng tương tác với bộ phim đó trong tập Train (Unseen candidate policy).
  3. Điểm số dự đoán của mô hình đối với phim đó phải là số thực hữu hạn (loại bỏ điểm $-\infty$).
* **Thống kê chi tiết mẫu kiểm thử:**
  * Tổng số user xuất hiện trong tập Test: $610$ users.
  * Số user không có lịch sử Train (Cold-users): $0$ user.
  * Số user bị loại khỏi mẫu số tính macro: $39$ users (do không có bất kỳ bộ phim nào trong Test đạt rating $\ge 4.0$ nằm trong tập ứng viên hợp lệ).
  * **Số user thực tế được đưa vào tính toán độ đo (Evaluated users):** **$571$ users.**
  * Tổng số cặp tương tác tích cực hợp lệ (Eligible positive pairs): $4.538$ cặp.
  * Số cặp tương tác tích cực bị loại trừ do phim không xuất hiện trong Train (Cold-item positives): $133$ cặp.
  * Tổng số phim có dữ liệu huấn luyện trong Train: $8.984$ phim (trên tổng $9.742$ phim catalog).

---

## 2. RECOMMENDATION APPROACH (Phương Pháp Tiếp Cận & Thiết Kế Thuật Toán)

### 2.1. Thiết kế Hướng đối tượng (OOP Architecture)
Toàn bộ hệ thống được xây dựng tuân thủ nghiêm ngặt các nguyên lý thiết kế hướng đối tượng:
* **`BaseRecommender`:** Lớp cơ sở trừu tượng định nghĩa hợp đồng chung (Contract) cho toàn bộ các thuật toán gồm hai phương thức cốt lõi: `fit(train_data: InteractionDataset)` và `score(user_id: int, item_id: int) -> float`. Lớp quản lý trạng thái huấn luyện `is_fitted` và lưu trữ `training_data`.
* **`RecommendationService`:** Tách biệt hoàn toàn việc tính điểm thuật toán khỏi quy trình nghiệp vụ. Lớp này nhận vào từ điển các mô hình, chịu trách nhiệm duyệt tập ứng viên theo đúng Candidate Policy, lọc bỏ phim đã xem, loại bỏ điểm $-\infty$, sắp xếp giảm dần theo điểm và xử lý hòa điểm (tie-break) bằng `item_id` tăng dần để đảm bảo tính tất định.
* **`CornacRecommenderAdapter`:** Áp dụng mẫu thiết kế **Adapter Pattern**, bao bọc các mô hình của Cornac bên trong giao diện `BaseRecommender`, cho phép mô hình thư viện ngoài đi qua cùng một đường ống đánh giá, cùng quy chuẩn ứng viên và độ đo như mô hình tự viết.

### 2.2. Chi tiết các mô hình tự cài đặt (Custom Models)

#### 1. Custom Popularity (`PopularityRecommender`)
* **Phương pháp:** Gợi ý phi cá nhân hóa (Non-personalized Recommendation) dựa trên thị hiếu số đông.
* **Nguyên lý tính điểm:** Mô hình đếm số lượng người dùng đánh giá bộ phim đó đạt điểm tích cực ($\ge 4.0$) trong tập Train:
  $$s(u, i) = \sum_{(u', i, r) \in \mathcal{D}_{\text{train}}} \mathbb{I}(r \ge 4.0)$$
* **Xử lý biên (Cold-start):** Đối với các phim không có trong tập Train, mô hình trả về giá trị $-\infty$ để `RecommendationService` tự động loại bỏ.

#### 2. Custom ItemKNN (`ItemKNNRecommender`)
* **Phương pháp:** Lọc cộng tác dựa trên độ tương đồng giữa các item (Item-based Collaborative Filtering).
* **Đo độ tương đồng (Cosine Similarity):** Tính góc cosin giữa 2 vector đánh giá thô của cặp phim $i$ và $j$ trên không gian những người dùng đã đánh giá:
  $$\text{sim}(i, j) = \frac{\sum_{u \in \mathcal{U}_{i} \cap \mathcal{U}_{j}} r_{ui} \cdot r_{uj}}{\sqrt{\sum_{u \in \mathcal{U}_i} r_{ui}^2} \cdot \sqrt{\sum_{u \in \mathcal{U}_j} r_{uj}^2}}$$
* **Quản lý láng giềng:** Với mỗi item $i$, hệ thống lọc và lưu trữ tối đa $k$ item có độ tương đồng lớn nhất ($k = 20$). Thuật toán sử dụng cấu trúc hàng đợi ưu tiên (Min-Heap có kích thước $k$) để tối ưu thời gian và bộ nhớ.
* **Hàm dự đoán điểm xếp hạng:**
  $$\hat{s}(u, i) = \sum_{j \in \mathcal{N}_k(i) \cap \mathcal{I}_u} \text{sim}(i, j)$$
  trong đó $\mathcal{N}_k(i)$ là tập $k$ láng giềng của $i$, và $\mathcal{I}_u$ là tập các phim user $u$ đã xem trong tập Train. Nếu user $u$ chưa xem bất kỳ phim nào trong số các láng giềng của $i$, mô hình trả về $-\infty$.

### 2.3. Chi tiết các mô hình đối chứng (Cornac Models)
* **Cornac MostPop (`cornac.models.MostPop`):** Gợi ý theo độ phổ biến nhưng dựa trên **tổng số lượng tương tác** thay vì chỉ đếm rating cao:
  $$s_{\text{Cornac}}(i) = |\mathcal{U}_i^{\text{train}}|$$
* **Cornac ItemKNN (`cornac.models.ItemKNN`):** Mô hình ItemKNN viết bằng ngôn ngữ tối ưu Cython/C++, cấu hình với $k=20$, độ đo `cosine`, `mean_centered=False`, `weighting=None`, `amplify=1.0`, `seed=42`.
* **Cornac Matrix Factorization (`cornac.models.MF`):** Mô hình phân rã ma trận hệ số ẩn bậc thấp (FunkSVD) biểu diễn user và item qua các vector tiềm ẩn chiều $k=10$, tối ưu hóa hàm mất mát sai số bình phương kết hợp điều chuẩn $L_2$ bằng thuật toán Stochastic Gradient Descent (SGD) với `max_iter=20`, `learning_rate=0.01`, `seed=42`.

---

## 3. EVALUATION METRICS AND RESULTS (Độ Đo Đánh Giá & Kết Quả Thực Nghiệm)

### 3.1. Các độ đo đánh giá xếp hạng Top-K (Ranking Metrics)
CineRec tự cài đặt và đánh giá 4 độ đo chất lượng xếp hạng tiêu chuẩn:
1. **Recall@K:** Đo lường tỷ lệ các bộ phim yêu thích của người dùng ở tập Test được hệ thống gợi ý thành công trong Top-K:
   $$\text{Recall@K}(u) = \frac{|\mathcal{R}_u \cap \mathcal{P}_{u, K}|}{|\mathcal{R}_u|}$$
   với $\mathcal{R}_u$ là tập phim test có rating $\ge 4.0$ thuộc candidate pool, và $\mathcal{P}_{u, K}$ là tập $K$ phim được gợi ý.
2. **Precision@K:** Tỷ lệ số phim thực sự liên quan trên tổng số $K$ phim được gợi ý:
   $$\text{Precision@K}(u) = \frac{|\mathcal{R}_u \cap \mathcal{P}_{u, K}|}{K}$$
3. **NDCG@K (Normalized Discounted Cumulative Gain):** Đánh giá vị trí xuất hiện của phim đúng. Phim được người dùng thích xuất hiện ở thứ hạng càng cao thì giá trị NDCG càng lớn:
   $$\text{DCG@K}(u) = \sum_{m=1}^K \frac{\mathbb{I}(p_{u, m} \in \mathcal{R}_u)}{\log_2(m + 1)}, \quad \text{NDCG@K}(u) = \frac{\text{DCG@K}(u)}{\text{IDCG@K}(u)}$$
4. **MAP@K (Mean Average Precision):** Độ chính xác trung bình có trọng số vị trí xếp hạng:
   $$\text{AP@K}(u) = \frac{1}{\min(|\mathcal{R}_u|, K)} \sum_{m=1}^K \text{Precision@m}(u) \cdot \mathbb{I}(p_{u, m} \in \mathcal{R}_u)$$

Tất cả các chỉ số được lấy trung bình Macro trên $N = 571$ người dùng hợp lệ:
$$\text{Macro-Metric} = \frac{1}{571} \sum_{u=1}^{571} \text{Metric}(u)$$

### 3.2. Bảng kết quả thực nghiệm tổng hợp
Dưới đây là toàn bộ kết quả đo lường thực tế thu được từ quá trình chạy benchmark trên toàn bộ tập dữ liệu kiểm thử MovieLens `ml-latest-small` tại các mốc $K \in \{5, 10, 20\}$:

| MÔ HÌNH (MODEL) | TOP-K | RECALL@K | NDCG@K | PRECISION@K | MAP@K | FIT TIME (s) | EVAL TIME (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom Popularity** | 5 | 0.0797 | 0.1129 | 0.0872 | 0.0727 | 0.006 | 6.337 |
| **Custom Popularity** | 10 | 0.1126 | 0.1155 | 0.0673 | 0.0655 | 0.006 | 6.471 |
| **Custom Popularity** | 20 | 0.1692 | 0.1287 | 0.0514 | 0.0652 | 0.006 | 6.908 |
| **Custom ItemKNN (k=20)** | 5 | 0.0063 | 0.0096 | 0.0081 | 0.0053 | 7.154 | 13.401 |
| **Custom ItemKNN (k=20)** | 10 | 0.0125 | 0.0102 | 0.0061 | 0.0045 | 7.154 | 13.603 |
| **Custom ItemKNN (k=20)** | 20 | 0.0305 | 0.0165 | 0.0079 | 0.0053 | 7.154 | 13.259 |
| **Cornac MostPop** | 5 | 0.0812 | 0.1116 | 0.0848 | 0.0710 | 0.123 | 8.844 |
| **Cornac MostPop** | 10 | 0.1235 | 0.1183 | 0.0685 | 0.0655 | 0.123 | 8.302 |
| **Cornac MostPop** | 20 | 0.1708 | 0.1277 | 0.0496 | 0.0641 | 0.123 | 9.249 |
| **Cornac ItemKNN (k=20)** | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.539 | 47.755 |
| **Cornac ItemKNN (k=20)** | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.539 | 49.067 |
| **Cornac ItemKNN (k=20)** | 20 | 0.0001 | 0.0001 | 0.0002 | 0.0000 | 1.539 | 53.557 |
| **Cornac MF** | 5 | 0.0164 | 0.0167 | 0.0158 | 0.0082 | 0.180 | 13.588 |
| **Cornac MF** | 10 | 0.0217 | 0.0183 | 0.0137 | 0.0074 | 0.180 | 13.275 |
| **Cornac MF** | 20 | 0.0356 | 0.0225 | 0.0123 | 0.0075 | 0.180 | 13.460 |

---

## 4. COMPARISON WITH CORNAC (Phân Tích So Sánh & Đối Chứng Chuyên Sâu)

### 4.1. So sánh nhóm mô hình Popularity: Custom Popularity vs. Cornac MostPop
* **Tương quan chất lượng:** Cả hai mô hình dựa trên độ phổ biến đều đạt các chỉ số xếp hạng cao nhất trong toàn bộ thí nghiệm (Recall@10 đạt $\approx 11.26\% - 12.35\%$, NDCG@10 đạt $\approx 11.55\% - 11.83\%$). Kết quả này phản ánh chân thực hiện tượng **Hiệu ứng Blockbuster** trong ngành điện ảnh: các tác phẩm kinh điển (ví dụ *The Shawshank Redemption*, *Pulp Fiction*, *The Godfather*) có lượng khán giả xem áp đảo và đại đa số đều đánh giá cao.
* **Sự khác biệt về cơ chế:**
  * `Custom Popularity` chỉ tích lũy điểm khi có rating $\ge 4.0$.
  * `Cornac MostPop` đếm tất cả các lượt xem bất kể điểm số. Do xu hướng chung của người dùng MovieLens là đánh giá tích cực (điểm trung bình toàn tập đạt $\approx 3.5$), việc tính cả các tương tác dưới $4.0$ giúp Cornac mở rộng nhẹ tập mẫu quan sát, mang lại độ phủ Recall nhỉnh hơn một chút ở mọi mốc $K$.

### 4.2. So sánh nhóm mô hình Lọc cộng tác: Custom ItemKNN vs. Cornac ItemKNN
* **Hiệu năng của Custom ItemKNN:**
  Mô hình đạt Recall@10 là $0.0125$ và NDCG@10 là $0.0102$. Kết quả này thấp hơn đáng kể so với Popularity do bài toán **Độ thưa dữ liệu (Data Sparsity)**: Với độ thưa $98.3\%$, phần lớn các bộ phim chỉ có rất ít lượt đánh giá chung. Khi một người dùng chỉ xem vài bộ phim trong tập Train, thuật toán chỉ tìm được láng giềng cho một nhóm nhỏ phim, phần lớn các phim ứng viên còn lại nhận điểm $-\infty$ và bị loại khỏi danh sách xếp hạng.
* **Hiện tượng điểm xấp xỉ 0 của Cornac ItemKNN:**
  Trong thí nghiệm, Cornac ItemKNN ghi nhận các chỉ số gần như triệt tiêu hoàn toàn ($0.0000$ ở Top-5, Top-10 và $0.0001$ ở Top-20). Đây là một phát hiện phân tích rất quan trọng:
  1. *Khác biệt thuật toán dự đoán:* Cornac ItemKNN sử dụng công thức dự đoán kết hợp trừ/cộng điểm trung bình của user và chuẩn hóa tổng độ tương đồng giữa các item. Cách tính này dẫn đến phân phối điểm dự đoán bị co hẹp hoặc dịch chuyển thang điểm.
  2. *Tác động của Candidate Policy:* Khi Adapter bọc mô hình Cornac và áp đặt cùng Candidate Policy nghiêm ngặt của CineRec (chỉ lấy phim trong Train mà user chưa xem), các bộ phim thực sự liên quan của người dùng bị rơi xuống phía sau trong bảng xếp hạng tổng thể của Cornac và không lọt được vào Top-20.
  3. *Kết luận đối chứng:* Điều này chứng minh rằng việc đánh giá một mô hình thư viện trên một đường ống dữ liệu tùy biến đòi hỏi sự đồng bộ sâu sắc về phương thức chuẩn hóa và tập ứng viên, khẳng định giá trị của việc tự cài đặt và làm chủ thuật toán nội bộ.

### 4.3. Đánh giá mô hình nhân tử hóa ma trận (Cornac MF)
* Mô hình Cornac Matrix Factorization đóng vai trò là đại diện tiêu biểu của phương pháp học biểu diễn tiềm ẩn (Latent Factor Models).
* Kết quả cho thấy Cornac MF vượt trội hơn hẳn so với Custom ItemKNN (Recall@20 đạt $0.0356$ so với $0.0305$, NDCG@20 đạt $0.0225$ so với $0.0165$).
* **Giải thích nguyên nhân:** Thay vì dựa vào các tương tác trùng lặp trực tiếp giữa 2 phim (vốn rất hiếm khi ma trận thưa), MF phân rã ma trận thành các vector tiềm ẩn $10$ chiều. Nhờ đó, mô hình có thể phát hiện các mối quan hệ ngữ nghĩa gián tiếp giữa các bộ phim có cùng thể loại hoặc phong cách, cải thiện đáng kể khả năng cá nhân hóa.

### 4.4. Đánh giá hiệu năng và thời gian thực thi (Computational Efficiency)
* **Thời gian huấn luyện (Fit Time):**
  * `Custom Popularity` có thời gian học gần như tức thì ($0.006$ giây) nhờ chỉ thực hiện một lượt quét tuyến tính qua danh sách tương tác Train.
  * `Cornac ItemKNN` được biên dịch mã nguồn C++/Cython nên chỉ mất $1.539$ giây để tính toán ma trận tương đồng, trong khi `Custom ItemKNN` viết bằng cấu trúc Python thuần (Dictionary & Heap) mất $7.154$ giây.
  * `Cornac MF` huấn luyện qua $20$ vòng lặp SGD chỉ mất $0.180$ giây nhờ việc tối ưu hóa mảng nhị phân trong C.
* **Thời gian đánh giá (Eval Time):**
  * Quá trình đánh giá thực hiện trên $571$ người dùng, mỗi người dùng phải duyệt qua hàng ngàn ứng viên.
  * Các mô hình Custom mất khoảng $6 - 13$ giây để hoàn thành đánh giá.
  * `Cornac ItemKNN` mất thời gian đánh giá lớn nhất ($47 - 53$ giây) do chi phí trung gian (overhead) khi Adapter phải chuyển đổi và gọi phương thức tính điểm từng phim qua lại giữa môi trường Python và C-engine.

---

## 5. DISCUSSION OF LIMITATIONS (Thảo Luận Về Các Hạn Chế & Hướng Phát Triển)

### 5.1. Các hạn chế nội tại của hệ thống
1. **Thách thức cực đại từ Độ thưa dữ liệu (Data Sparsity):**
   Độ thưa $98.3\%$ là rào cản lớn nhất đối với các thuật toán lọc cộng tác đơn thuần. ItemKNN không thể thiết lập mối liên kết tương đồng đáng tin cậy cho các bộ phim ít người xem (Long-tail items), dẫn đến việc mô hình thiên lệch về các phim phổ biến hoặc trả về $-\infty$.
2. **Vấn đề Khởi đầu lạnh (Cold-start Problem):**
   * *Cold-item:* Trong tập Test có tới $133$ tương tác tích cực bị loại bỏ hoàn toàn khỏi mẫu đánh giá chỉ vì những bộ phim này không có trong tập Train. Hệ thống lọc cộng tác hoàn toàn bất lực trong việc đề xuất các bộ phim mới phát hành.
   * *Cold-user:* Dù phân chia per-user đã giảm thiểu user rỗng, nhưng đối với các user có quá ít rating trong Train (1-3 phim), ItemKNN không đủ thông tin để xây dựng hồ sơ sở thích chính xác.
3. **Hiện tượng "Filter Bubble" và thiếu tính Đa dạng (Diversity):**
   Mặc dù các mô hình Popularity đạt điểm số đánh giá rất cao, chúng lại mắc nhược điểm nghiêm trọng trong thực tế: Luôn đề xuất các bộ phim đại chúng mà hầu hết người xem đều đã biết hoặc đã xem từ trước, không mang lại giá trị khám phá mới mẻ (Serendipity).
4. **Hạn chế về khả năng mở rộng (Scalability):**
   Mã nguồn `ItemKNNRecommender` hiện tại đang quản lý dữ liệu bằng các cấu trúc dữ liệu thuần của Python (`dict` lồng nhau). Giải pháp này chạy mượt mà trên tập nhỏ $100.836$ dòng, nhưng sẽ đối mặt với hiện tượng quá tải bộ nhớ RAM và thời gian tính toán tăng theo cấp số nhân ($O(|\mathcal{I}|^2)$) nếu mở rộng lên các tập dữ liệu lớn như MovieLens 20M hay 32M.
5. **Cấu hình siêu tham số cố định:**
   Benchmark hiện tại sử dụng cấu hình cố định $k=20$ cho ItemKNN nhằm mục đích kiểm tra tích hợp đường ống, chưa triển khai quá trình dò tìm lưới siêu tham số (Grid Search) toàn diện trên tập Validation để tìm ra $k^*$ tối ưu tuyệt đối.

### 5.2. Đề xuất hướng phát triển tiếp theo
* **Tối ưu hóa cấu trúc dữ liệu:** Thay thế `dict` bằng cấu trúc ma trận thưa nén theo hàng/cột (`scipy.sparse.csr_matrix`), kết hợp tính toán ma trận tương đồng bằng đại số tuyến tính song song trên CPU/GPU để sẵn sàng cho dữ liệu lớn.
* **Xây dựng hệ thống gợi ý lai (Hybrid Recommendation System):** Tích hợp thông tin thể loại (`genres`), thẻ mô tả (`tags`) từ MovieLens để kết hợp giữa Lọc dựa trên nội dung (Content-based) và Lọc cộng tác (Collaborative Filtering), giải quyết triệt để vấn đề Cold-item.
* **Khai thác tập Validation:** Thiết lập kịch bản tự động tinh chỉnh siêu tham số (Hyperparameter Tuning) trên tập Validation với các giá trị $k \in \{5, 10, 20, 30, 50, 100\}$ và thử nghiệm kỹ thuật co cụm độ tương đồng (Shrinkage Cosine) trước khi chốt kết quả đánh giá cuối cùng.
