# Phân công và mốc nội bộ

Mốc dưới đây là mục tiêu nhóm, **không phải hạn chính thức được giảng viên xác nhận**. Hạn nộp dự kiến theo nhóm: 11/11/2026. B tập trung ICPC tới hết 18/10; A, C, D dùng hợp đồng này và fake model để làm trước.

| Người | File sở hữu chính | Việc phải làm và điều kiện hoàn thành | Phối hợp |
|---|---|---|---|
| **A — Data + điều phối** | `entities/*`, `data/*`, `tests/test_data.py`; UML data | Parse `ratings.csv`/`movies.csv` UTF-8 của `ml-latest-small`, kiểm tra header/thiếu/sai/trùng, split mặc định **80/10/10**; mọi partition giữ catalog và cặp không giao. Test seed lặp lại, user train support, lỗi file/dữ liệu. Đầu ra `InteractionDataset`/`DatasetSplits` đúng hợp đồng. | Chốt với C cách phân bổ theo user và làm tròn (còn chờ nhóm duyệt); công bố sample dataset cho B/D; điều phối PR và review của D. |
| **B — Model** | `models/*`, `tests/test_models.py`; UML model | Chọn công thức popularity, tự viết ItemKNN, cache/ma trận nội bộ từ train; `fit/score` tuân thủ API, `num_neighbors` độc lập `top_k`; test score, tie, cold registered user, unknown ID, pre-fit, empty train. Không dùng Cornac. | Review C; giải thích chính sách score/-inf cho C/D. B triển khai chính sau 18/10. |
| **C — Evaluation + benchmark** | `evaluation/*`, `benchmarks/*`, `tests/test_evaluation.py`, `experiments/*`; UML evaluation | Viết Recall@K, NDCG@K, Evaluator; test bằng vector tính tay và fake model; cùng Service/metrics cho adapter Cornac, chỉ xét user có lịch sử train và relevant eligible; ghi số user/cold item bị loại, seed/cấu hình/kết quả. Đầu ra `dict[str,float]` và báo cáo thực nghiệm có thể lặp lại. | Chốt split với A; review B. Có thể viết metrics/tests trước khi B xong. |
| **D — Service + CLI** | `services/*`, `main.py`, `tests/test_services.py`; UML service | Hoàn thiện CLI, error messages, integration tests với sample/fake model; `recommend` trả `list[Recommendation]` unseen, sắp điểm giảm và ID tăng. Khi có B, chạy end-to-end thật. | Review A; gom UML chung, cùng cả nhóm giải quyết lỗi tích hợp. |

Mỗi người tự cập nhật UML module của mình và viết test; mọi người chuẩn bị giải thích được một lần gọi từ load → split → fit → recommend → evaluate, và sửa được một lỗi nhỏ trong phần mình.

## Mốc

| Ngày | Kết quả kiểm được |
|---|---|
| 15/10 | Bốn người duyệt `module_contracts.md`, cách split, metric, quy tắc ứng viên; mở bốn nhánh. |
| 20/10 | A có loader/split, C có metrics/evaluator bằng fake model, D có CLI/service tests, B bắt đầu thuật toán sau ICPC. |
| 25/10 | Chạy xuyên suốt dữ liệu thật → model tự viết → Top-K, có integration test. |
| 31/10 | Có Cornac đối chứng trên cùng split và quy trình. |
| 04/11 | Hoàn thành các thí nghiệm, kiểm tra rò rỉ dữ liệu và báo cáo số liệu. |
| 08/11 | Source, unit tests, README, Design Document, Experimental Report, UML, slides. |
| 10/11 | Tổng duyệt demo/bảo vệ cá nhân và gói nộp. |

## Trong 48 giờ tới (13–15/10)

- **A:** Dùng `ml-latest-small` đã kiểm, chốt phương thức split, test CSV có dấu phẩy trong title và dữ liệu lỗi, tạo PR cho loader/split; điều phối thống nhất hợp đồng.
- **B:** Chỉ cần duyệt API `fit/score`, quy tắc ID lạ/cold-start và tên `num_neighbors`; công thức similarity, trọng số và tuning để sau ICPC.
- **C:** Viết test Recall/NDCG với ví dụ tính tay, thiết kế tập ứng viên và sơ đồ bảng thí nghiệm Cornac; dùng fake model để kiểm Evaluator.
- **D:** Test service với fake model, phác CLI và integration test nhỏ; cùng A kiểm tra đường đi end-to-end.

Yêu cầu trong đề bài Word còn có thêm tài khoản GitHub giảng viên `lthoang` vào project; A cần xác nhận với nhóm và tự thực hiện trên repository thật khi sẵn sàng. Bộ khung không thao tác quyền từ xa.

