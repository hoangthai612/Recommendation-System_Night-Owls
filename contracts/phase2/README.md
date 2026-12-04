# Chữ ký tham chiếu Phase 2

Các `.pyi` ở đây giúp review trước khi A/B/C/D triển khai. Đây không phải stub
package phân phối cho type checker, không phải module import runtime và không tự
ghi đè chữ ký package `cinerec`. Chủ module phải cập nhật code thật cùng tests.
API.md chứa semantics, errors, invariants và trạng thái cần xác nhận.

`models.pyi`: phần bổ sung và MF. `data.pyi`: loader/metadata/split mới.
`services.pyi`: profile/candidate facade đề xuất. Không rút gọn schema evaluator
phức tạp thành dictionary tùy ý: C triển khai DTO/report theo đặc tả đã gửi và
API.md; schema JSON phải có version, counts/status/per-user rows.
