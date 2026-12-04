# CineRec — Hệ thống gợi ý phim hướng đối tượng

> **Phase 2:** xem [điểm bắt đầu](docs/phase2/README.md), [API](docs/phase2/API.md) và [TODO](TODO.md). Nhánh `phase-2` giữ toàn bộ phase 1; khung mới chưa phải tính năng đã triển khai.

CineRec là đồ án xây dựng hệ thống gợi ý phim bằng Python theo thiết kế
Object-Oriented Programming (OOP). Dự án sử dụng MovieLens để xây dựng,
đánh giá và so sánh các mô hình gợi ý trên cùng một quy trình dữ liệu.

## Mục tiêu

- Tự cài đặt hai phương pháp gợi ý: Popularity và ItemKNN.
- Có thể mở rộng Matrix Factorization sau khi hai model chính hoàn thành.
- Trả về danh sách Top-K phim cho một user qua cùng một Service.
- Đánh giá bằng Recall@K, NDCG@K, Precision@K và MAP@K trên tập test.
- So sánh với mô hình trong Cornac bằng cùng dữ liệu, tập ứng viên và metric.
- Tổ chức code thành các module có API chung, unit tests và UML.

## Kiến trúc

```text
MovieLens CSV
    → Data: load, kiểm tra, chia train/validation/test
    → Models: fit trên train, tính ranking score
    → Services: lọc ứng viên, trả Top-K
    → Evaluation: tính metric và đối chứng Cornac
```

Mã nguồn ở `src/cinerec/`. `main.py` là điểm vào CLI; `tests/` chứa
unit tests; `benchmarks/` dành cho đối chứng Cornac. API và sơ đồ lớp
được mô tả trong [API giữa các module](docs/module_contracts.md) và
[architecture](docs/architecture.md).

Thư viện tham khảo cho phần đối chứng: [Cornac (PreferredAI)](https://github.com/PreferredAI/cornac).

## Dữ liệu và quy trình đánh giá

Dự án bắt đầu với MovieLens `ml-latest-small`, đọc `ratings.csv` và
`movies.csv` từ bộ dữ liệu tải riêng. Tỷ lệ train/validation/test mặc
định là **80/10/10** với `random_seed=42`, chia theo từng user.
Model chỉ học từ train; validation dùng để chọn cấu hình; test dùng
để báo cáo kết quả cuối.

Chi tiết bộ dữ liệu và các quy tắc đánh giá đã chốt được ghi trong
[dataset choice](docs/dataset_choice.md) và
[API giữa các module](docs/module_contracts.md). Dataset không được đưa
vào repository.

## Cài đặt và kiểm tra

Yêu cầu Python 3.10 trở lên. Tại thư mục gốc dự án:

```powershell
python -m pip install -e .
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m compileall -q src tests main.py benchmarks
```

Loader, splitter, hai model, Service, metrics, Evaluator và CLI đã có
code tích hợp. Đặt `movies.csv` và `ratings.csv` trong
`data/ml-latest-small/`, hoặc truyền đường dẫn thư mục dataset riêng:

```powershell
python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model popularity
python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model item_knn --num-neighbors 20
```

Cài dependency tùy chọn để chạy đối chứng Cornac:

```powershell
python -m pip install -e ".[benchmark]"
python benchmarks/cornac_benchmark.py --data-dir data/ml-latest-small --top-k 10 --output experiments/results.json
```

`--mock` chỉ dùng để thử bằng dữ liệu mô phỏng. Khi đã truyền dataset
thật, lỗi đọc dữ liệu sẽ dừng chương trình, không tự chuyển sang mock.
Kết quả kiểm tra tích hợp và các giới hạn ở
[Integration check](docs/integration_check.md). Cấu hình chạy thử cố
định chưa thay thế bước chọn tham số bằng validation cho báo cáo cuối.

## Tài liệu

- [Phân công công việc](docs/team_tasks.md): file phụ trách, việc cần làm
  và tiêu chí bàn giao cho từng thành viên.
- [API giữa các module](docs/module_contracts.md): hàm và kiểu dữ liệu chung.
- [Architecture](docs/architecture.md): thiết kế và UML.
- [Coding conventions](docs/coding_conventions.md): quy ước code.
- [Dataset choice](docs/dataset_choice.md): lựa chọn MovieLens và lưu ý
  khi mở rộng dữ liệu.
- [Integration check](docs/integration_check.md): cách chạy, kết quả kiểm tra và điểm cần lưu ý.
