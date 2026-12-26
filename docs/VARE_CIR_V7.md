# VARE-CIR V7 · Logic, kiểm chứng và chạy lại

V7 xếp hạng ảnh theo ảnh tham chiếu và câu chỉnh sửa. Giữ cố định OpenCLIP ViT-B/32 và Qwen2.5-VL-7B-Instruct NF4. V6.1 K80 là đối chứng. M2 margin ưu tiên giữ chất lượng, M1 + M2 thử giảm số ảnh cần xác minh. M3 dùng để kiểm tra vai trò chọn ảnh neo. Không cập nhật trọng số, không đọc nhãn để chọn nhánh.

## Một truy vấn đi qua những bước nào?

1. **Mô tả.** Qwen đọc ảnh nguồn và câu chỉnh sửa, sinh mô tả đích q_core. Ví dụ với ảnh một xe đạp đỏ bên tường và yêu cầu đổi xe sang xanh, mô tả cần giữ xe đạp, bức tường và đổi màu xe. Đây là ví dụ minh họa.
2. **Truy hồi.** CLIP mã hóa ảnh và văn bản. Kết hợp ba danh sách SLERP đa mức, text-to-image và R1-SLERP bằng Reciprocal Rank Fusion. Mỗi nhánh đóng góp trọng số chia cho 60 cộng thứ hạng. Loại ảnh nguồn, lấy tối đa 200 ứng viên. CIRR lưu thêm thứ tự toàn kho cho bước tính subset.
3. **Xác minh.** Qwen so ảnh ứng viên với yêu cầu, lấy log-odds Yes/No. Chấm 50 ảnh, quyết định M1 trước khi đọc bất kỳ logit nào từ hạng 51–80. Nếu cần thì chỉ chấm thêm 30. Với pool tối đa 50, chấm toàn bộ rồi bỏ mở rộng.
4. **Chọn mở rộng và ảnh neo.** Áp dụng M2 skip rồi mới xét M3. Lever 2 tìm thêm ảnh theo bảng dưới. Bỏ ảnh nguồn và ứng viên trùng, dùng lại logit đã biết. Lever 3 tắt.
5. **Hợp nhất.** Sắp xếp lại phần đã chấm, nối phần còn lại theo thứ tự cũ, loại trùng. Ở CIRR, nối tiếp danh sách đầy đủ trước khi lọc nhóm. Chỉ đưa nhãn vào scorer sau khi hoàn thành ranking.

## Các quyết định trong policy.py

| Cờ | Điều kiện và tác động |
|---|---|
| m1_early_stop | Đếm ít nhất 5 logit ≥ 1,5 và có ít nhất 4 ID chung trong Top-5 của K32 và K50 thì dừng ở 50. Tắt M1 thì tiến tới 80 nếu đủ ứng viên. |
| m2_skip_expansion | Kiểm tra lại tại K đã chọn bằng cùng hai ngưỡng. So K50 với K32 hoặc K80 với K50. Nếu đủ tin cậy thì trả ranking cơ sở. |
| m2_expansion_margin | Trừ 0,12 đúng một lần cho ảnh mở rộng ngoài K, sau khi hợp nhất điểm. Bật riêng margin vẫn chạy mở rộng. |
| m3_anchor_select | Khi đến K80 và cần mở rộng, so hai nhóm neo K50 và K80. Với mỗi neo, lấy số lần vào Top-3 chia cho 1 cộng số mốc đã có neo trong pool, xét 20, 32, 50, 80. Chọn K50 chỉ khi trung bình cao hơn. Hòa hoặc thiếu nhóm thì chọn K80. |

Điểm cuối là logit chuẩn hóa chặn ở ±5, cộng 0,10 lần điểm truy hồi chuẩn hóa chặn ở ±3 của ảnh trong K, trừ margin nếu áp dụng. Ảnh ngoài K có phần điểm truy hồi bằng 0. Chuẩn hóa logit trên tập đã chấm sau hợp nhất. Ví dụ ứng viên mới đạt 1,08 trước margin sẽ còn 0,96 và đứng sau ảnh cũ đạt 1,00.

| Logit lớn nhất ở lượt đầu | Lever 2 mặc định |
|---|---|
| ≥ 1,5 | Tối đa 3 neo mạnh, Real-I2I lấy tối đa 20 ảnh |
| Từ 0 đến dưới 1,5 | Tối đa 2 neo, 10 ảnh Real-I2I và 10 ảnh Rocchio |
| Dưới 0 | Dùng phản hồi âm Rocchio, tối đa 20 ảnh |

Hai nhánh sau có thể mở thêm một lượt nếu tìm được neo đạt 1,5. Lấy tối đa 2 neo mới và 10 ảnh. Các giá trị trên theo [cấu hình mặc định](../configs/vare_v7.yaml). Xem [policy](../zscir/vare_v7/policy.py), [mở rộng](../zscir/vare_v7/expansion.py) và [runner](../zscir/vare_v7/runner.py).

## Chạy và kiểm chứng

- **Replay CPU** dùng hai ô đầu của [VARE_V7.ipynb](../notebook/VARE_V7.ipynb), sau đó gọi `replay_v61("VARE_CIR_Kaggle.zip")` trong ô riêng. Cache cần stage2_pools.npz, stage3_global_logits.jsonl, lever2_expansion_logits_k50.jsonl và lever2_expansion_logits.jsonl. Cần annotations/val.json bên ngoài hoặc trong gói VARE_CIR_Kaggle.zip. Không cần ảnh cho replay. Kiểm tra đúng 220 truy vấn và 17.600 logit. Quét K khác chỉ ở ranking cơ sở vì cache mở rộng chỉ có K50 và K80.
- **Live** dùng cùng notebook, chọn Run All. `RESUME = False` tạo phiên mới. `RESUME = True` chọn ZIP tương thích mới nhất trong output hoặc Kaggle Input. Có thể đặt CHECKPOINT để chọn ZIP cụ thể. Thiếu ZIP phù hợp thì dừng. `MODE` chỉ gồm `smoke` hoặc `full`. Đặt `POLICY = "all"` để chạy 1 lượt GPU thu K50+K80 rồi chấm đủ 10 policy trên CPU (hoặc chọn 1 policy cụ thể để đo tốc độ GPU thật). Đặt `RUN_TEST = True` để tự chạy Test ẩn tương ứng theo `DATASET` (`circo`: `test.json`, `cirr`: `test1`) bằng `TEST_POLICY` đã khóa; riêng CIRR có thể đặt `RUN_TEST = "only"` để chạy thẳng `test1` mà không chạy Val.
- **CIRCO** dùng Val 220 để phát triển, Test 800 để xuất dự đoán. **CIRR** dùng smoke trên Train, full trên Val, `RUN_TEST = "only"` (hoặc CLI `--mode test1`) chạy trực tiếp 4.148 query ẩn. Kiểm số ảnh theo split RC2 và CIRR_COUNTS trong [loader](../zscir/cirr.py). Xuất recall Top-50 và recall_subset Top-3 từ cùng ranking đầy đủ. Không chấm cục bộ tập ẩn.
- **FashionIQ** tính R@10/50 riêng Dress, Shirt, Toptee rồi lấy trung bình. **GeneCIS** tính R@1/2/3 trên bốn tác vụ theo pool đã cấp và crop của từng truy vấn.

| Mốc CIRCO Val | mAP@5 | Tổng lượt xác minh logic | Dừng K50 | Có mở rộng |
|---|---:|---:|---:|---:|
| v61_k80 | 33,497 | 22.080 | 0 | 220 |
| m2_margin | 33,686 | 22.080 | 0 | 220 |
| m1_m2 | 33,468 | 19.690 | 43 | 165 |

Đây là mốc replay cache V6.1. Kiểm tra paired_ci.csv với bootstrap theo ảnh tham chiếu, seed 17, 10.000 lần. Giảm 10,82% lượt xác minh logic chưa chứng minh tốc độ GPU tăng tương ứng.

## Đọc báo cáo và tiếp tục phiên

- total_logical_verifs cộng K với số logit mở rộng theo quy ước pilot. total_actual_vlm_calls đếm ứng viên xác minh phải tính mới, không đếm batch hay mô tả ban đầu. Replay có 0 cuộc gọi thật.
- gpu_time_s cộng thời gian CUDA event của các lượt forward Yes/No thành công trên từng GPU. Ô trống nghĩa là không có đo đạc. Không gồm CLIP, sinh mô tả, tải ảnh hoặc lượt OOM. query_elapsed_sum_s cộng thời gian xử lý Stage 3 từng truy vấn, có thể lớn hơn thời gian thực khi chạy song song. wall_s đo lần gọi pipeline được ghi trong manifest, không cộng dồn mọi phiên.
- Worker ghi JSONL riêng. Tiến trình cha đóng ZIP định kỳ theo số query hoàn tất hoặc thời gian. ZIP chỉ lấy dòng đã ghi xong. Nếu phiên bị ngắt, gắn checkpoint mới nhất làm input, giữ nguyên dataset, split, policy, run ID và cấu hình. Dùng lại đúng index CLIP của gallery hoặc dựng lại. Checkpoint không chứa embeddings.npy.
- Chạy kiểm tra CPU từ gốc repo bằng `python -m unittest discover -s tests -p 'test_vare_v7*.py'` và `python -m unittest discover -s tests -p 'test_cirr_test1.py'`. Kiểm tra thêm trên T4×2 bằng một phiên smoke, ngắt sau ZIP đầu và xác nhận ID hoàn thành không chạy lại.
