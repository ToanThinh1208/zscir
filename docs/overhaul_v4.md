# ZSCIR Overhaul Summary (v3.1 → v3.2 → v4.0)

Tài liệu này tóm tắt toàn bộ các thay đổi đã triển khai theo 4 giai đoạn tách biệt theo tag git:

| Tag | Commit / Phiên bản | Mục tiêu |
|---|---|---|
| `v3.1-frozen` | `423c409` (`zscir-v3.1-qwen7b`) | Mốc gốc trước đại trùng tu (POSIX+LF source digest `ec90f80545ce`) |
| `v3.1-resume` | `tools/` + `notebook/ZSCIR_Resume_Kaggle_Colab.ipynb` | Hệ thống resume độc lập, **0 sửa đổi** trong `zscir/` và `baseline/`, ưu tiên `Replay → Metrics → Live` |
| `v3.2` | `zscir-v3.2-qwen7b` | Sửa parsing/fallback/retry, tăng `max_new_tokens=512`, thêm phễu `table_diagnostics.csv`, đồng bộ metric theo từng dataset |
| `v4.0` | `zscir-v4.0-qwen7b` | 5 trụ cột thuật toán mới (`P-v4`) + ma trận ablation đầy đủ ngay trong cùng pipeline |

## 1. Khôi phục FashionIQ v3.1 (bị quá giờ)

Dùng `notebook/ZSCIR_Resume_Kaggle_Colab.ipynb` với:

- `PIN_COMMIT = "423c4091348c17779304c1292960d289ceb82499"`
- `PREVIOUS_OUTPUT = "<đường dẫn tới zscir_runs/...-90ab5f9f4e2d>"`
- `MEASURE_LIVE = True` (tự động tính và lưu `partial_metrics.csv` **trước** khi chạy live benchmark)

Xem chi tiết tại [resume.md](resume.md).

## 2. Những lỗi đã sửa ở ZSCIR v3.2

1. **Parsing & cặp đối lập (`zscir/schema.py`)**: tách validation `q0` khỏi `conditions`; chấp nhận text thừa ngoài `{...}` và trường phụ không nguy hại; tự sửa `id` trùng/thiếu thay vì làm nổ cả `q0`; nới `_pair()` cho mạo từ (`a/an/the`), số ít/số nhiều (`person`/`people`, `-s/-es/-ies`), chủ thể giữa cụm qua common-frame stripping; vẫn giữ bộ lọc chống khác chủ thể và câu ghép nhiều mệnh đề.
2. **Token budget & retry (`config/default.json`, `zscir/models.py`, `zscir/engine.py`)**: nâng `max_new_tokens` từ `384` lên `512`; thêm task `initial_q0` để retry tối đa 1 lần khi JSON ban đầu có `{` nhưng bị cắt cụt/lỗi.
3. **R1 SLERP Fallback (`zscir/engine.py`)**: khi `q0` thất bại hoàn toàn, thay fallback câu `instruction` thuần (mất chủ thể) bằng `SLERP(v_ref, t_instr, w)` dùng sẵn `self.ref_vector` (0 lượt gọi VLM/CLIP ảnh thêm).
4. **Metric & Telemetry (`zscir/reports.py`, `zscir/authors.py`, `zscir/presentation/benchmark.py`)**:
   - Thêm hàng `macro` + stratified cluster bootstrap CI 95% cho **GeneCIS** (cùng FashionIQ).
   - Báo cáo song song dataset `primary_metric` (`mAP@5` cho CIRCO, `R@10` cho FashionIQ) trong `table_h1.csv`, `table_ablation.csv`, `summary.md`, `posthoc/errors.csv`, `posthoc/subgroups.csv`.
   - Sửa `fig_quality_cost.png` lọc duy nhất 1 nhóm đại diện (`macro` khi có).
   - Thêm `table_diagnostics.csv` ghi rõ phễu lỗi, kích hoạt selector, oracle `{A,F,M}` và hồi quy rewrite.
   - Bổ sung `aggregation="macro"` trong `zscir/authors.py::paired()`.

## 3. Năm trụ cột thuật toán của ZSCIR v4.0

Tất cả nhánh v3 (`B0..B4`, `P`, `P-stop`, `P-gate`, `R0..R4`) được giữ nguyên để đối chứng trực tiếp trên cùng tập truy vấn.

| Trụ cột | File | Thay đổi chính |
|---|---|---|
| 1. Reference-preserving retrieval | `zscir/engine.py` | Tính `a_ref`, `b_ref` bằng `SLERP(v_ref, t_0/t_1, alpha)` dùng sẵn `self.ref_vector` (0 chi phí encode ảnh) |
| 2. Unified Candidate Pool | `zscir/path.py` | `candidate_union`: hợp `Top-K(a_ref) ∪ Top-K(b_ref) ∪ Envelope`, hoạt động ngay cả khi `A == F` |
| 3. Top-K Attribute Reranking | `zscir/selector.py` | `score_pool`: chấm `S_rerank = S_base + η_G·G - η_L·L + γ·W` cho toàn bộ ứng viên Top-K (khớp `mAP@5..50`, `R@10/50`) |
| 4. Tie-break Verifier | `zscir/selector.py` | `accept_v4`: lọc cứng bảo toàn thuộc tính (không biến `pass` của `A` thành `fail`), phạt `unclear`, phá hòa bằng `S_rerank` (sửa ca CIRCO query 145) |
| 5. Adaptive Drift Guard | `zscir/selector.py`, `config/prompts.json` | `adaptive_base_scores`: tự động giảm trọng số `q1` khi `cos(t0, t1)` thấp hoặc `gap` ban đầu cao; siết prompt `rewrite` giữ chủ thể/bối cảnh |

### Ma trận Ablation v4.0

- `P-v4-ref`: chỉ thêm Reference Embedding SLERP + Drift Guard.
- `P-v4-rerank`: `P-v4-ref` + Top-K Union + Attribute Reranking (0 lượt verify).
- `P-v4-clip-tie`: đầy đủ verifier nhưng phá hòa bằng `S_base` (CLIP thuần).
- `P-v4-nodrift`: đầy đủ `P-v4` nhưng tắt Drift Guard (dùng trọng số `0.5`).
- `P-v4`: đầy đủ cả 5 trụ cột (mặc định trong `full` cho cả 4 dataset và `live.first`).

## 4. Kỷ luật chống leakage trước khi chạy Full

Các tham số mặc định trong `config/default.json["v4"]` (`alpha=0.8`, `pool_k=25`, `eta_g=0.15`, `eta_l=0.20`, `verify_top=3`, `drift_floor=0.70`, `unclear_penalty=0.25`) chỉ là điểm khởi đầu. Mọi tinh chỉnh phải thực hiện trên **CIRR `dev` (40) / `pilot` (120)** rồi khóa cứng trước khi chạy đánh giá chính thức trên `CIRR val`, `CIRCO val`, `FashionIQ val`, `GeneCIS`.
