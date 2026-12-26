# ZSCIR — VARE-CIR (V6.1 & V7)

[Logic V7, cách chạy và kiểm chứng](docs/VARE_CIR_V7.md)

## Bài toán & Motivation

**Zero-Shot Composed Image Retrieval (ZS-CIR)** nhận đầu vào là một **ảnh tham chiếu** và **yêu cầu chỉnh sửa bằng văn bản**, sau đó xếp hạng các ảnh đích phù hợp nhất trong kho ảnh mà **không cần huấn luyện lại mô hình**.

- Truy hồi thuần CLIP nhanh nhưng dễ bỏ sót ảnh đích với các chỉnh sửa tinh vi hoặc kết hợp nhiều ràng buộc.
- Xác minh toàn bộ kho ảnh bằng VLM quá tốn chi phí GPU.
- **VARE-CIR** kết hợp `OpenCLIP ViT-B/32` và `Qwen2.5-VL-7B-Instruct` (NF4): truy hồi đa nhánh (SLERP + T2I + R1-SLERP), xác minh `Yes/No` log-odds trên top ứng viên, rồi mở rộng quanh các ảnh neo đã xác minh (Real-I2I + Contrastive Rocchio + 2-Hop Rescue).
  - **V6.1 (`cer/`)**: bản đối chứng cố định.
  - **V7 (`zscir/vare_v7/`)**: tối ưu chi phí và bảo vệ thứ hạng bằng các cờ policy độc lập (M1 dừng sớm, M2 skip/margin, M3 ablation), hỗ trợ Replay CPU, lưu checkpoint ZIP và cho phép chạy Test sau Val khi bật `RUN_TEST`.

## Các bộ dữ liệu đánh giá

| Dataset | Quy mô | Metric chính |
| --- | --- | --- |
| **CIRCO** *(mặc định V7)* | `val`: 220 truy vấn; `test`: 800 truy vấn ẩn trên 123.403 ảnh COCO unlabeled | `mAP@5` (`@10/25/50`) |
| **CIRR** | `val`: 4.181 truy vấn; `test1`: 4.148 truy vấn ẩn | `R@1/5/10/50`, `Subset@1/2/3` |
| **FashionIQ** | `val`: 6.016 truy vấn (Dress, Shirt, Toptee; gallery tách riêng từng nhóm) | `R@10/50` từng nhóm & trung bình macro |
| **GeneCIS** | 8.032 truy vấn trên 4 tác vụ (FA, CA, FO, CO; pool 10–15 ảnh/truy vấn) | `R@1/2/3` |

Chi tiết nguồn và cấu trúc dữ liệu xem [docs/data.md](docs/data.md).

## Điểm vào nhanh

- **Dữ liệu & EDA**: [01_Prepare_Datasets.ipynb](notebook/01_Prepare_Datasets.ipynb), [02_Dataset_EDA.ipynb](notebook/02_Dataset_EDA.ipynb)
- **V6.1 đối chứng**: [CER_CIR_Pilot_Kaggle.ipynb](notebook/CER_CIR_Pilot_Kaggle.ipynb)
- **V7**: [VARE_V7_Replay.ipynb](notebook/VARE_V7_Replay.ipynb) (CPU), [VARE_V7_Live.ipynb](notebook/VARE_V7_Live.ipynb) (Kaggle T4×2, mặc định `DATASET = 'circo'`)
- **Kiểm thử CPU**: `python -m unittest discover -s tests`
