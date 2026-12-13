# Phân công và bàn giao Phase 2

Đề xuất dựa trên vai trò A/B/C/D hiện có. Mỗi người xác nhận phần mình trước khi
nhóm coi là phân công cuối. Báo tiến độ bằng PR/test thực tế, không bằng số file tạo.

| Owner | File / module | Bàn giao tối thiểu |
| --- | --- | --- |
| A — Khoa | entities/movie_metadata.py; data/movielens_1m_loader.py; repository.py; loaders.py; movielens_loader.py; splitter.py; splitter_factory.py; dataset.py; exports | load small/1M cùng dataset; metadata; split policies deterministic; tests encoding/boundaries/cold catalog/pickle |
| B — Bình | models/matrix_factorization.py; profile_scorer.py; Base/Popularity/ItemKNN; exports | MF fit/score + fold-in; profile snapshot; read-only neighbors; fit_revision; tests phép tính/lifecycle/no-mutation |
| C — Nhân | evaluation/results.py, protocols.py, detailed_evaluator.py, coverage/diversity/retention, scenarios, runner/statistics; phase2 benchmark | plan/targets cố định, đủ zero-history rows; profile study; report per-user; chống leakage; validation tuning |
| D — Thái | model_store.py; recommendation_service.py; profile_recommendation_service.py; selector/session/elicitation service; main.py, interactive.py | artifact, profile serving, explicit pool, fallback source counts, hỏi/skip/finish, CLI và integration |
| A + C/D | entities/elicitation.py | chỉ một bộ DTO, cùng tên/type/validation; xác nhận owner trước sửa |

## B: thứ tự làm để tự hiểu model

1. Giữ phase 1 làm mốc; đọc/viết lại từng cụm Base → Popularity → ItemKNN, chạy
   tests cũ sau mỗi bước. Không xóa tests để làm code mới pass.
2. MF: ID-index → vectors → prediction → observed-only loss → SGD/regularization.
3. Kiểm tra tiny fixture tính tay, refit/reset, bad config, cold IDs và loss hữu hạn.
4. Fold-in: giữ item vectors; học user vector từ profile. prepare một lần/ranking.
5. ItemKNN/Popularity profile API, neighbors accessor, Base revision.
6. Bàn giao fake/small fixture và ví dụ gọi cho C/D trước khi chờ dataset thật.

NMF bỏ khỏi scope. Không giao B viết UI, metrics hoặc session orchestration.
Tham số mô hình/validation chưa được xem là tối ưu chỉ vì đã có default trong skeleton.

## Dependency cần giải quyết sớm

- B/C/D review prepare_profile và PreparedProfile trước khi ghép MF.
- C/D thống nhất có làm đầy đủ hỏi đáp trong bản nộp và ai nhận session/selector.
- A chỉ tạo elicitation DTO sau khi nhận xác nhận C/D, tránh hai schema khác nhau.
- C tự phân background/target users; A chỉ thêm helper nếu C yêu cầu và chốt contract.
- Adaptive selector theo ItemKNN graph không mặc nhiên hoạt động cho MF.
- D thêm UI nếu nhóm chốt; CLI hiện là đường demo có trong hai đề xuất.
- Người tổng hợp report chưa được chỉ định; mỗi owner tự viết nội dung/thực nghiệm phần mình.

## Mốc mục tiêu (cần cả nhóm xác nhận)

Hạn nhóm/user xác nhận: **13/12/2026**, thuyết trình **17/12/2026**.
Mục tiêu sớm: 08/12 có model/profile và đường chạy nhỏ; 09–10/12 tích hợp,
11–12/12 chạy cấu hình đã chốt, sửa lỗi/report. Nếu 06/12 MF chưa đúng trên tiny
fixture thì báo nhóm để điều chỉnh. Không coi mốc này là bảo đảm thời lượng.

## Test phải chứng minh

- A: CSV không đổi; DAT latin-1/::; schema lỗi; split disjoint và boundary.
- B: cùng profile như history thì ItemKNN khớp legacy; MF finite prediction,
  no hidden-history reuse; fold-in không đổi item vectors/model; refit invalidate;
  profile sessions độc lập; empty/unsupported → -inf; unknown → lỗi.
- C: cohort/candidates cố định; zero-history không biến mất; denominator/status
  đúng; thay test labels không đổi score/câu hỏi trước chấm; per-user report.
- D: score giảm/ID tăng; pool giữ nguyên; không duplicate; primary rồi fallback;
  load/save same results; skip không thành rating; end-to-end hỏi → profile → ranking.
