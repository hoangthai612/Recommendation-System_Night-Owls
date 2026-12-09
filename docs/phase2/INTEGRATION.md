# Chạy, tích hợp và làm việc trên nhánh Phase 2

## Tình trạng hiện tại

Phase 1 vẫn chạy nguyên vẹn. Khung API/MF chưa phải tính năng hoàn thành.
Không có lệnh MF, hỏi đáp hay web mới được quảng cáo là chạy được ở thời điểm tạo khung.

```powershell
python -m pip install -e .
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model item_knn
```

Không commit dataset, venv, pickle/model weights, session riêng, kết quả lớn.
Small và 1M do từng máy tải riêng. Không giả lập 1M bằng cách đổi đuôi file CSV.

## Chỗ nối mới (mã minh họa, chưa chạy end-to-end)

```python
# A: chỉ số/ratings đúng hợp đồng, không cho scorer nhìn test.
repo = create_repository(data_dir)
dataset = repo.load()
metadata = repo.load_movie_metadata()
splits = split_interactions(dataset)  # hoặc policy đã chọn trước

# B: warm-start baseline
model = MatrixFactorizationRecommender(random_seed=42)
model.fit(splits.train)
score = model.score(user_id, item_id)

# B/D: fold-in một lần cho profile đang thấy
prepared = model.prepare_profile({10: 5.0, 20: 2.0})
for candidate_id in candidate_ids:
    score = prepared.score(candidate_id)
# D sort/drop -inf/rank; C giữ explicit pool khi đánh giá.
```

Với profile_sparsity, dùng `background_train` đã bỏ target-user interactions thay
cho `splits.train` trong ví dụ. Candidate_ids ở ví dụ là pool do caller chuẩn bị,
không phải các target test được chuyển cho model. Các số 10/20 chỉ minh họa;
fixture/data thật phải có những ID đó trong catalog.

Mỗi lần nhận rating mới: tạo mapping profile mới và gọi prepare_profile lại.
Không prepare lại cho từng candidate. Không thêm rating phiên vào _user_ratings
hoặc train dataset đang dùng chung. Không gọi helper private của lớp khác.

## Vai trò của phase-2 trong Git

`phase-2` là nhánh tích hợp chung, phát triển tiếp từ `origin/develop`.
`develop`/`main` và lịch sử phase 1 không bị xóa hoặc rewrite.
Nên mỗi người tạo branch riêng từ phase-2 rồi PR về phase-2 để tránh đè file nhau.

```powershell
# Chỉ dùng sau khi nhánh phase-2 đã được chia sẻ lên origin.
git fetch origin
git switch -c feature/phase2-models origin/phase-2
# Tên tương ứng: phase2-data / phase2-evaluation / phase2-services
# Làm phần mình, test, commit, push nhánh cá nhân; PR base=phase-2.
```

Không sửa API chung độc lập mà không báo caller. PR thay API cần nêu chữ ký,
semantics/exception, owner chịu ảnh hưởng, test và phần còn TODO.
Không merge vào develop/main cho đến khi phase-2 đạt điều kiện tích hợp nhóm.
Lệnh publish nhánh tích hợp (chưa tự thực thi): `git push -u origin phase-2`.

## Gate tích hợp

1. Baseline tests đạt như trước; không sửa kỳ vọng phase 1 để che regression.
2. Module mới có tests thật và một tiny path chạy qua các layer.
3. C/D chạy fake prepared scorer trước khi MF xong, không chờ nhau để viết mọi thứ.
4. Model không đọc metadata/test để học nếu contract không cho phép.
5. Chốt dataset/split/config/mask seeds trước test; báo pure/fallback riêng.
6. Chạy small trước; 1M có cohort seed cố định nếu quá lâu, báo đúng quy mô.
7. Cập nhật TODO, README lệnh thật, report raw outputs và giới hạn đo được.

## Skeleton và kiểm tra

`src/cinerec/models/profile_scorer.py` là typing contract thật, không có thuật toán.
`matrix_factorization.py` đã có MF/fold-in và export từ Models; xem
[MF_HANDOFF.md](MF_HANDOFF.md). Service cũ dùng được khi caller đăng ký tên mf; CLI chưa thêm cờ MF.
`contracts/phase2/*.pyi` dùng để đọc/review chữ ký; không được đặt lên PYTHONPATH
hay dùng làm output benchmark. Không thêm tests pass giả hoặc bỏ qua module cũ.
