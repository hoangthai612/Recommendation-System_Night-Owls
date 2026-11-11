# Quy ước code và Git

## Python

- Python 3.10+, type hints cho public API, bốn khoảng trắng, PEP 8.
- Class `PascalCase`; method, function, biến `snake_case`; hằng số `UPPER_SNAKE_CASE`; trạng thái nội bộ tiền tố `_`.
- Dùng `user_id`, `item_id`, `rating`, `ranking_score`, `similarity_score`, `num_neighbors`, `top_k`; tránh `a`, `b`, `tmp` ở logic chính.
- Lỗi dữ liệu/đầu vào dùng exception trong `cinerec.exceptions`; không `except Exception` rồi trả danh sách rỗng.
- Mọi module mới có unit tests ca đúng, ca biên và ca lỗi. Người sửa API phải cập nhật `module_contracts.md` và UML trong cùng PR.
- Không commit dữ liệu MovieLens, file thí nghiệm lớn, môi trường ảo. Không nhập Cornac vào package model tự viết.

## Làm việc nhóm

Một repository chung với bốn nhánh `feature/data`, `feature/models`, `feature/evaluation`, `feature/services`. Nhánh tích hợp là `develop`; không chỉnh sửa trực tiếp nhánh này. Mỗi PR cần ít nhất một thành viên khác review. A điều phối và xử lý các thay đổi API giữa các phần; D phụ trách tích hợp service/CLI, nhưng cả nhóm cùng xử lý tích hợp. Mỗi người phải đọc được API và test của ba phần còn lại.

Quy trình ngắn:

```powershell
git switch develop
git pull
git switch -c feature/data             # thay bằng nhánh của mình
# sửa code, docs, tests của module
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
git add src tests docs
git commit -m "Implement data loader and split"
git push -u origin feature/data
```

Sau đó tạo Pull Request vào `develop`, ghi rõ thay đổi API chung, kết quả test và phần chưa xong; nhờ người khác review rồi mới merge. Khi API chung trên `develop` thay đổi, cập nhật nhánh và giải quyết xung đột với chủ module liên quan. Lệnh trên là **hướng dẫn cho nhóm**; bộ khung này không thực hiện push, merge hay thay đổi quyền repository.

