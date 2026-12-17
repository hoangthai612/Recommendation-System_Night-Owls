# CineRec — tiến độ Phase 2

Đọc [điểm vào Phase 2](docs/phase2/README.md). Đây là checklist triển khai;
chữ ký hàm/file skeleton không được tính là tính năng hoàn thành.

## Khung tích hợp

- [x] Tạo nhánh local phase-2 từ origin/develop, giữ toàn bộ phase 1.
- [x] Đối chiếu baseline: 96 tests OK ngày 04/12/2026.
- [x] Viết phạm vi/API/phân công/tích hợp và vấn đề cần review.
- [x] Tạo ProfileScorer/PreparedProfile typing contracts và skeleton MF.
- [ ] A/B/C/D xác nhận các API v0.1 cần review.
- [ ] Chia sẻ nhánh lên origin và mở PR/nhánh từng owner.

## A — Data

- [x] MovieLens1M loader + auto detect; test latin-1/::.
- [x] MovieMetadata sidecar + load_movie_metadata.
- [x] Temporal + global ratio policies; timestamp boundaries/quantiles.
- [x] Giữ catalog/cold items, regression small và pickle round-trip.

## B — Models

- [x] MF: ID mapping, observed-only loss, SGD, config validation, lifecycle.
- [x] MF fold-in + prepare_profile, không mutate model chung.
- [x] Popularity score_profile + prepared scorer.
- [x] ItemKNN score_profile + prepared scorer.
- [x] Base fit_revision, tăng mỗi fit attempt kể cả lỗi.
- [x] ItemKNN read-only item_neighbors.
- [x] MF: 20 tests tính tay/config/refit/cold/empty/unsupported/profile independence.
- [x] Popularity: 5 profile tests, giữ nguyên cách đếm rating train >=4.
- [x] ItemKNN: 13 tests profile/neighbor, tính tay, lifecycle, độc lập và tràn số.
- [ ] Validation chọn cấu hình, train small rồi 1M, ghi loss và config.
- [x] Export MF từ package Models; dùng Python chuẩn.
- [x] Demo local: profile riêng và bổ sung rating vào lịch sử cho cả 3 model.
- [x] Smoke MF và ItemKNN trên 1M; chưa phải kết quả tune chất lượng.
- [x] Đồng bộ UML/contract/docs phần Model theo code phase 2.
- [x] D tích hợp registry MF vào CLI.

## C — Evaluation

- [ ] Fixed plan/targets/candidates/cohorts và zero-history rows.
- [ ] Coverage, retention, ILD và undefined/status/counts.
- [ ] Profile sparsity, masks, fold-in path, per-user reporting.
- [ ] Chốt pure/fallback, validation-only tuning, subset 1M theo seed.
- [ ] Elicitation evaluation và uncertainty theo phạm vi nhóm duyệt.

## D — Service/demo

- [x] Model artifact + context/split policy, load/save tests (`src/cinerec/services/model_store.py`, `ModelStoreTests`).
- [x] Top-K tối ưu tương đương phase 1, tie-break không đổi (`heapq.nlargest`, `ServiceTopKEquivalenceTests`).
- [x] Fallback cold-start (`default_fallback`/`fallback_model`) và `recommend_hybrid` (`minmax`/`rank`) trong `RecommendationService` (`ServiceFallbackAndHybridTests`).
- [x] CLI `fit`/`recommend`/`evaluate`/`tune`/`compare`, tương thích lệnh cũ (`main.py`, `CliPhase2WorkflowTests`).
- [ ] Explicit candidate API, profile serving, fallback source counts.
- [ ] Hỏi rating/skip/finish và selector/session theo API nhóm chốt.
- [ ] Quyết định có UI/hybrid trong bản nộp hay không.

## Tích hợp và báo cáo

- [ ] Tiny end-to-end: train → hỏi/nhận rating → prepare → rank → metrics.
- [ ] Chạy regression và test mới; lưu lệnh/kết quả thật.
- [ ] Chạy small/1M với cấu hình đã chốt, lưu raw outputs/provenance.
- [ ] Mỗi người viết phần report, thống nhất người tổng hợp.
- [ ] Demo hoàn chỉnh, giới hạn, slide và luyện giải thích code.
- [ ] Nộp 13/12, chuẩn bị thuyết trình 17/12.
