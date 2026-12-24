# Hướng dẫn Resume phiên chạy ZSCIR bị quá giờ

Notebook chuyên dụng: `notebook/ZSCIR_Resume_Kaggle_Colab.ipynb` (dùng chung cho `CIRR`, `CIRCO`, `FashionIQ`, `GeneCIS`).

Các công cụ `tools/resume_audit.py` và `tools/resume_manager.py` nằm ngoài `zscir/` và `baseline/` nên **không làm thay đổi `source_versions()` hash**, đảm bảo tương thích ngược 100% với các checkpoint `v3.1-frozen` (commit `423c4091348c17779304c1292960d289ceb82499`).

## Điều kiện bắt buộc để resume

| Đầu vào | Có thể resume? | Ghi chú |
|---|---|---|
| Thư mục run đầy đủ (`zscir_runs/<run_name>/`) | Có | Chứa `lock/`, `index/`, `shards/`, `replay/` |
| File ZIP chứa nguyên thư mục run | Có | Tự kiểm tra dung lượng đĩa và giải nén an toàn |
| `results.zip` (chỉ có báo cáo/CSV) | Không | Thiếu `index/embeddings.npy` và các shard |
| Log ZIP (`*_logs/*.zip`) | Không | Chỉ có `console.log` và `session.json` |
| Chỉ có `lock/config.json` | Không | Thiếu `lock/locked.json` và shard |

## Thứ tự ưu tiên an toàn

1. **Discovery & Audit**: Quét `/kaggle/input` và `/kaggle/working/zscir_runs`, kiểm tra SHA-256 của từng shard (`lock`, `index`, `evidence`, `replay`, `live`, `evaluation`, `report`).
2. **Verify & Pin**: Xác minh mã nguồn, `prompts`, `protocol_lock.json`, và khẳng định `ctx.root.name == previous_run.name` trước khi suy luận.
3. **Evidence → Replay**: Chỉ chạy các shard `pending` hoặc `corrupted`; bỏ qua hoàn toàn các shard đã hợp lệ.
4. **Metrics trước Live**: Ngay khi xong `replay`, notebook tạm tắt `ctx.live` để tính metric và xuất `partial_metrics.csv` + `results.zip` **trước** khi chạy live timing.
5. **Live benchmark**: Nếu còn thời gian (sau khi trừ `SAFETY_MINUTES`), tiếp tục các block `live` chưa hoàn thành và cập nhật lại báo cáo.

## Ghi chú cho FashionIQ v3.1

- Đặt `PIN_COMMIT = "423c4091348c17779304c1292960d289ceb82499"` khi resume run `zscir-v3.1-qwen7b-fashioniq-full-90ab5f9f4e2d`.
- Đặt `PIN_COMMIT = None` khi resume các run `v3.2` hoặc `v4.0` mới nhất.
- Phiên FashionIQ cũ có `previous = null`, nên notebook giữ `pilot_run = None` và tự suy luận `extended = True` từ danh sách methods trong `lock/config.json`.
