# ItemKNN profile API — bàn giao 11/12/2026

Giữ nguyên thuật toán fit, cosine, heap, số neighbor và tie-break của phase 1.
`score(user_id, item_id)` vẫn dùng lịch sử train. API profile chỉ dùng mapping
rating caller cung cấp; không tự thêm lịch sử ẩn hoặc fit lại graph.

```python
prepared = model.prepare_profile({10: 5.0, 20: 1.0})
score = prepared.score(30)  # prepare một lần cho cả lượt xếp hạng
score = model.score_profile({10: 5.0, 20: 1.0}, 30)  # gọi gộp tương thích
neighbors = model.item_neighbors(30)  # tuple[(neighbor_id, similarity), ...]
```

- Cả legacy score và profile score dùng chung `_score_with_ratings`.
- Chỉ cộng rating nằm trong graph neighbor đã chọn toàn cục khi fit; không tìm
  lại top-neighbors bên trong profile. Không giao nhau, profile rỗng hoặc phim
  không có train support trả `-inf`, không tự fallback.
- Input Mapping, ID int thuộc catalog, rating int/float dương hữu hạn, không bool.
  Rating được copy thành float. Generic API không ép thang sao; UI kiểm tra thang.
- Unknown ID báo UnknownItemError; mapping/rating sai báo InvalidDataError;
  chưa fit báo ModelNotFittedError. Tràn số khi chấm báo InvalidDataError.
- Prepared profile không sửa model hay caller mapping, độc lập với profile khác.
  Sau refit thành công báo InvalidRequestError; sau fit lỗi báo ModelNotFittedError.
- Neighbor accessor trả tuple chỉ đọc, similarity giảm dần, hòa ID tăng dần;
  known cold item trả tuple rỗng. `fit_revision` snapshot là property chỉ đọc.
- Demo Streamlit dùng được rating bổ sung lẫn profile riêng với ItemKNN. Khi bổ sung
  cho user, UI kết hợp train history + rating mới rồi loại phim đã chấm khỏi ứng viên.
  Câu hỏi vẫn chọn từ phim phổ biến; chưa triển khai selector thích nghi trên graph.

13 tests mới trong `tests/test_item_knn_profile.py`: công thức tính tay, khớp
legacy, không dùng hidden history, cold/empty/no overlap, top-neighbor toàn cục,
tuple/tie-break, caller mutation/session isolation, input lỗi, revision/refit,
tràn số và pickle round-trip. Không thay đổi các module Evaluation của Nhân.

## Kiểm tra thực tế

- Suite tại checkout không kèm dataset: 147 tests, 143 đạt, 4 skip do không copy
  dữ liệu vào repo. Dataset được giữ ở máy và không commit lên GitHub.
- Chạy riêng với `E:\ml-1m\ml-1m`: loader/split thật, fit ItemKNN 20 neighbors
  trên train; service trả 10 phim unseen, prepared profile toàn lịch sử cho điểm
  bằng legacy score. Profile 5 rating trả điểm hữu hạn hoặc -inf đúng hợp đồng.
- Streamlit AppTest trên ml-latest-small: train ItemKNN, Top-10, thêm rating vào
  user hiện tại và tính lại gợi ý; guest profile rỗng được nhắc chấm thêm.
- Đây là kiểm tra chức năng, chưa phải thí nghiệm chất lượng trước/sau bổ sung rating.
