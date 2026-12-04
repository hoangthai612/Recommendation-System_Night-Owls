# Quyết định và vấn đề cần review

## Đã thống nhất trong phiên làm việc với Bình

- Giữ phase 1 và lịch sử Git; tạo nhánh tên hợp lệ `phase-2`.
- B làm MF + fold-in; NMF bỏ khỏi phase 2.
- Bình tự viết lại code phần model; bộ khung không viết hộ thuật toán.
- MF và ItemKNN cùng phục vụ phản hồi/rating mới, theo trao đổi Bình/Nhân.
- Không điều khiển máy qua GUI. Khung được tạo bằng file/Git tools.
- Mốc nộp user sửa thành 13/12, thuyết trình 17/12; các bản đề xuất ghi 10/12 là bản cũ.

## API v0.1 cần C/D và A review

| Điểm | Đề xuất trong khung | Ai xác nhận |
| --- | --- | --- |
| Fold-in không bị lặp theo candidate | prepare_profile → PreparedProfile.score; score_profile làm compatibility | B/C/D |
| Primary/fallback mới | một ProfileRecommendationService, envelope có source/counts | C/D |
| Hỏi đáp và session | giữ luồng hỏi/skip/finish; chốt DTO theo C trước code | A/C/D |
| Adaptive selector cho MF | fixed/random dùng chung; graph adaptive cần ItemKNN hoặc thiết kế khác | B/C/D |
| SplitterFactory / quantiles | theo A; test timestamp ties và lỗi, không ép tỷ lệ sai timeline | A/C |
| 1M experiment population | toàn bộ hoặc cohort chọn trước theo seed, không chọn sau khi xem test | B/C |
| UI web / hybrid | chưa bắt buộc trong khung, không ghi đã triển khai | cả nhóm/D |
| Report tổng hợp | mỗi người viết phần mình; chưa chỉ định người ghép | cả nhóm |

## Các nhận định không được coi là kết quả

- 1M nhiều rating hơn không tự chứng minh MF tốt hơn.
- Fallback không bảo đảm đủ K nếu thiếu candidate, và coverage không chứng minh cá nhân hóa.
- Tốc độ dưới 100ms cần đo, không suy ra chỉ từ lưu model hoặc dùng heap.
- DTO pickle được không chứng minh mọi file pickle đều an toàn để load.
- Skeleton/type Protocol không đồng nghĩa thuật toán đã chạy hoặc tests tính toán đã đạt.

## Cách ghi thay đổi

Thêm mục ghi ngày, nội dung, owner xác nhận và file/test bị ảnh hưởng. Không chuyển
trạng thái thành “nhóm đã chốt” khi chưa có xác nhận thật. API phase 1 không đổi
trong đợt dựng khung này; phase 2 đề xuất ở API.md.
