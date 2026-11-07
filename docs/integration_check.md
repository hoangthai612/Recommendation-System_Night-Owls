# Kiểm tra tích hợp CineRec

## Code đã gộp

- Data của A: `feature/data`, commit `f607fcf`.
- Models của B: `feature/models`, commit `ebe79b8`.
- Evaluation, benchmark và CLI của C/D: có trong `develop`, commit `c487599`.
- Gộp trong nhánh `codex/integrate-cinerec-20261108` trước khi đưa vào `develop` trên máy.
- Merge Data không có conflict. Không push hoặc merge lên GitHub trong lần kiểm tra này.
- Không xác nhận được commit remote mới hơn: Git credential manager không chạy được trong môi trường kiểm thử. Các commit trên là bản đã được pull về máy.

## Các sửa đổi tích hợp

- Export đủ bốn metrics; giữ `MapAtK` là alias của `MAPAtK` để test C tương thích.
- Giữ cầu nối hook cũ/mới trong Base cho adapter và model giả của C/D.
- Metrics từ chối `top_k` sai kiểu; MAP không đếm lặp một relevant item.
- Evaluator tạo ranking trước khi dựng nhãn relevant; các model dùng chung Service và metrics.
- Adapter Cornac cache một vector điểm của user đang xét, xóa cache khi học lại. Lỗi engine được báo ra thay vì đổi thành điểm giả.
- Benchmark ghi JSON, phiên bản, cấu hình và số user/positive bị loại. Dataset thật bị lỗi sẽ dừng, không tự chuyển sang mock.
- Thông báo CLI khi không có kết quả bao gồm cả trường hợp model không xếp hạng được ứng viên.

## Kiểm tra đã chạy

- `96` tests passed, `0` failed, `0` skipped trên máy kiểm tra; bao gồm test loader/splitter với dataset thật.
- `compileall`: thành công cho `src`, `tests`, `main.py`, `benchmarks`.
- CLI Popularity và ItemKNN đều trả Top-5 cho user 1 từ CSV thật.
- Dataset thử nằm tại `E:/ml-latest-small`. Hai CSV cần thiết được sao chép vào `data/ml-latest-small` để chạy test A; thư mục này bị Git ignore.
- Python 3.12.14, Cornac 3.1.0. Môi trường dependency kiểm tra nằm ngoài repo; không thêm `.env` hoặc `.venv` vào repo.
- Vector điểm Cornac ItemKNN đã đối chiếu với API chấm từng phim trên ví dụ nhỏ và một mẫu dữ liệu thật, kết quả khớp.
- Mermaid trong tài liệu vẫn chưa được xác minh render bằng công cụ.

## Dataset và population

- MovieLens `ml-latest-small`: 610 user, 9.742 phim trong catalog, 100.836 rating.
- Split theo user, seed 42, tỷ lệ mục tiêu 80/10/10: train 81,200, validation 9,818, test 9,818.
- Benchmark kiểm tra Top-10, relevant rating >= 4.0. Item phải có trong train và chưa được user tương tác trong train.
- Có 610 user trong test; 0 user không có lịch sử train; 39 user có train nhưng không có relevant eligible bị loại.
- Có 571 user được tính macro metrics, 4538 positive eligible, 133 positive bị loại vì phim không có rating train.
- Train có 8984 phim được đánh giá.

## Kết quả chạy thử Top-10

| Model | Recall@10 | NDCG@10 | Precision@10 | MAP@10 | Fit (s) | Evaluate (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Custom Popularity | 0.112637 | 0.115475 | 0.067250 | 0.065510 | 0.006 | 17.749 |
| Custom ItemKNN (k=20) | 0.012456 | 0.010190 | 0.006130 | 0.004535 | 13.023 | 30.092 |
| Cornac MostPop | 0.123478 | 0.118329 | 0.068476 | 0.065546 | 0.126 | 21.823 |
| Cornac ItemKNN (k=20) | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 2.477 | 89.774 |
| Cornac MF | 0.021747 | 0.018264 | 0.013660 | 0.007371 | 0.247 | 21.702 |

Đây là kết quả kiểm tra tích hợp với cấu hình cố định, chưa tune trên validation. Không chọn model hay tham số bằng các kết quả test này. Cần hoàn thành thí nghiệm validation trước báo cáo kết quả cuối; khi đổi cấu hình, chạy và ghi nhận lại đúng protocol.

Các biến thể không đồng nhất: Popularity tự viết đếm rating >= 4, Cornac MostPop đếm mọi interaction. Custom ItemKNN dùng norm toàn bộ vector phim và k láng giềng toàn cục; Cornac 3.1.0 dùng cách chuẩn hóa trên user chung và cách dự đoán có hiệu chỉnh trung bình riêng. Tham số `mean_centered=False` của Cornac không làm hai cách dự đoán trở thành đồng nhất. Cornac MF chỉ là model đối chứng, không phải MF tự viết.

Cornac ItemKNN cho metrics bằng 0 trong lần chạy này. Kết quả được giữ nguyên; việc đối chiếu batch/scalar chỉ kiểm tra adapter, không chứng minh cấu hình này phù hợp dữ liệu. Không suy ra mô hình này luôn kém hơn từ một lần chạy.

File JSON đầy đủ được tạo cục bộ tại `experiments/integration_ml_small.json`; file kết quả lớn/JSON đang bị Git ignore theo cấu hình repo. Bảng trên lưu các số đo của lần chạy để nhóm tham khảo. Thời gian phụ thuộc máy và môi trường chạy.

## Chạy lại trong PowerShell

```powershell
python -m pip install -e ".[benchmark]"
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m compileall -q src tests main.py benchmarks
python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model popularity
python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model item_knn --num-neighbors 20
python benchmarks/cornac_benchmark.py --data-dir data/ml-latest-small --top-k 10 --output experiments/results.json
```

Cần đặt riêng hai CSV MovieLens vào `data/ml-latest-small`, hoặc thay `--data-dir` bằng thư mục dataset hiện có. Test tích hợp dataset thật của A sẽ skip nếu không tìm thấy thư mục mặc định này.
