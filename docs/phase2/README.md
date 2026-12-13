# CineRec — Phase 2

Phase 2 phát triển tiếp trên toàn bộ phase 1. Popularity, ItemKNN, loader,
splitter, Service, evaluator, CLI và tests cũ vẫn được giữ để chạy và đối chứng.
Không đổi tên package `cinerec`, không chuyển bản cũ thành một folder `legacy/`.

## Đọc theo thứ tự

1. [API](API.md): đầu vào, đầu ra, lỗi và chỗ nối A/B/C/D.
2. [Phân công](TASKS.md): file phụ trách và điều kiện bàn giao.
3. [Tích hợp](INTEGRATION.md): đường chạy cũ, đường chạy mới và Git.
4. [Quyết định](DECISIONS.md): điều đã thống nhất trong phiên làm việc và điểm cần nhóm xác nhận.
5. [TODO chung](../../TODO.md): tình trạng thực tế, không đánh dấu xong khi mới có chữ ký hàm.

## Phạm vi

| Phần | Phase 1 giữ lại | Phase 2 dự kiến |
| --- | --- | --- |
| A — Khoa | CSV small, entities, dataset, split theo user | loader 1M, metadata thể loại, temporal/global ratio split |
| B — Bình | Base, Popularity, ItemKNN và test model | Đã có MF + fold-in, profile API cả 3 model, neighbor accessor, fit revision và demo local |
| C — Nhân | 4 ranking metrics, evaluator, Cornac adapter | coverage, retention, ILD, fixed cohorts/candidates, thí nghiệm profile |
| D — Thái | Service, CLI và integration | lưu/tải model, Top-K, fallback, CLI; phối hợp hỏi đáp |

**NMF đã bỏ khỏi phạm vi.** MF không thay thế hai baseline. UI web và hybrid
không phải điều kiện để hoàn thành MF; việc giữ UI/hybrid và ai làm cần nhóm chốt.
API prepared profile của cả ba model đã có code/test và dùng được trong demo local.
Caller chuẩn bị một lần cho mỗi profile rồi chấm các ứng viên; không sửa model chung.

## Bàn giao phần Model

MF có 20 test riêng, ItemKNN profile có 13 test và Popularity profile có 5 test;
23 test Base/Popularity/ItemKNN cũ vẫn được giữ. Các test model đã được viết gọn
nhưng giữ nguyên ca kiểm tra. Xem [MF](MF_HANDOFF.md), [ItemKNN](ITEMKNN_HANDOFF.md),
[API](API.md), [UML](../models_uml.mmd) và [demo](../STREAMLIT_DEMO.md).
Chưa tune MF hoặc chốt so sánh chất lượng phase 2 trên 1M. NMF/BPR không tích hợp.
Các phần Data/Evaluation/Service do owner tương ứng cập nhật tiến độ.

## Trạng thái khung

- Đã tạo nhánh local `phase-2` từ `origin/develop` tại commit `f24f60968209ea99b2017b2eefc2e973fa5af975`.
- Đã kiểm tra baseline: `96 tests`, `OK` ngày 04/12/2026.
- Protocol profile và implementation MF/fold-in đã có; xem bàn giao MF bên trên.
- Data Layer phase 2 (`MovieMetadata`, `MovieLens1MRepository`, `create_repository`, 3 chiến lược split và `SplitterFactory`) đã có implementation và kiểm thử trên nhánh `phase-2`; các API Service/Evaluation cập nhật theo tiến độ owner trong `TODO.md`. Các file `.pyi` trong `contracts/phase2/` là bản chữ ký tham chiếu,
  không phải module chạy và không thay thế package `cinerec`.
- MF đã export từ package Models; CLI do D bổ sung registry/cờ theo hợp đồng nhóm.

## Hai đường chạy

```text
Phase 1: load CSV → split_interactions → fit(train) → recommend(user_id) → evaluate

Phase 2: load small/1M → chọn split → fit(train/background)
         → nhận visible ratings → prepare_profile một lần
         → chấm từng candidate → primary Top-K → Popularity bù nếu thiếu
         → đo trên plan/targets cố định, lưu báo cáo
```

Data/model/selector không được đọc rating test. Profile nhận ở thời điểm phục vụ
không được ghi vào model cộng đồng đang dùng chung. ModelArtifact chỉ chứa model
đã fit và metadata; không lưu session/profile tạm của người khác vào artifact.

## Tài liệu phase 1

- [API cũ](../module_contracts.md), [UML cũ](../architecture.md).
- [Phân công cũ](../team_tasks.md), [Integration check cũ](../integration_check.md).
- [Thực nghiệm cũ](../../experiments/experiment.md).

Tham khảo cách tách tài liệu chạy / tích hợp / checklist từ
[Griductive](https://github.com/bumbleboo021/griductive), đặc biệt
[README](https://github.com/bumbleboo021/griductive/blob/main/README_vi.md),
[Integration](https://github.com/bumbleboo021/griductive/blob/main/docs/INTEGRATION_vi.md)
và [TODO](https://github.com/bumbleboo021/griductive/blob/main/TODO_vi.md).
Chỉ tham khảo cách tổ chức; không nhập mã nguồn/thuật toán từ dự án đó.
