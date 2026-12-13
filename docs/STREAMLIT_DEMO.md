# CineRec — demo Streamlit local

Tại thư mục repository, dùng Python >=3.10:

```powershell
python -m pip install -e ".[ui]"
python -m streamlit run app.py --server.address 127.0.0.1
```

Mở http://127.0.0.1:8501. Dừng bằng Ctrl+C trong terminal. Không cần deploy.

Máy hiện tại đã chuẩn bị `.venv`; từ thư mục repo có thể chạy thẳng:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Chọn MovieLens 1M hoặc small, chọn model rồi bấm **Nạp dữ liệu & train**.
Loader tự nhận movies.csv/ratings.csv hoặc movies.dat/ratings.dat. Trên máy này
dataset 1M nằm ở `E:\ml-1m\ml-1m` và được tự tìm; có thể sửa đường dẫn trên sidebar.
Dataset small dùng `data/ml-latest-small`. Đổi cấu hình cần bấm lại.

- Gợi ý cho user: gọi RecommendationService hiện có, bỏ phim đã chấm trong train.
- Lịch sử rating: chỉ lấy train, không đưa validation/test vào dự đoán.
- Danh mục phim: tìm kiếm tên thật từ dữ liệu.
- Sở thích mới: API prepare_profile nếu model hỗ trợ; MF fold-in một lần rồi
  chấm ứng viên. ItemKNN dùng profile với graph neighbor cố định từ train.

Luồng bổ sung rating: lịch sử dưới ngưỡng cấu hình (mặc định 20) sẽ được nhắc
đánh giá thêm. Đây là ngưỡng UI, không phải ngưỡng chất lượng đã thực nghiệm.
Tab Sở thích mới mặc định kết hợp lịch sử train của user đang chọn với rating
bổ sung trong phiên. Năm câu hỏi ban đầu chọn phim có nhiều lượt >=4 sao trong
train, bỏ phim đã chấm; người dùng có thể bỏ qua hoặc tìm phim khác. Chưa có
chiến lược hỏi thích nghi. Không tự điền rating, không lấy thêm từ validation/test.
MF fold-in trên profile kết hợp; ItemKNN dùng rating kết hợp để chấm lại trên neighbor train, giữ nguyên model. Rating bổ sung chỉ tồn tại
trong session, được tách theo user/dữ liệu/split. Popularity vẫn không cá nhân hóa.

Popularity trả số lượt rating >=4, MF/ItemKNN trả ranking score. Không so trực tiếp
điểm giữa các model. Cấu hình MF mặc định chỉ để demo, chưa được tối ưu.
Model được cache dùng chung, profile từng phiên không sửa model đã train.
Đổi nội dung file dữ liệu (mtime/size) làm thay đổi cache key; không có lưu rating
lâu dài, poster từ dịch vụ ngoài, hoặc số liệu benchmark giả.

Kiểm tra ngày 09/12/2026: 1M có 6.040 users, 3.883 phim, 1.000.209 ratings.
Legacy split seed 42: 805.443 train, 97.383 validation, 97.383 test.
MF 8 factors, 2 epochs đã fit và trả Top-10/fold-in hữu hạn; chưa tune/benchmark chất lượng.
