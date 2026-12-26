# ZSCIR — VARE-CIR V6.1 & V7

Repo này chỉ giữ lại hai phiên bản chính thức của pipeline **VARE-CIR (Verified-Anchor Retrieval Expansion)** dùng `OpenCLIP ViT-B/32` (`laion2b_s34b_b79k`) và `Qwen2.5-VL-7B-Instruct` (NF4):

- **V6.1 (`cer/`)**: bản đối chứng cố định (K80, Lever 2 Real-I2I + Contrastive Rocchio + 2-Hop Rescue, Lever 3 tắt).
- **V7 (`zscir/vare_v7/` & `configs/vare_v7.yaml`)**: bản thiết kế lại theo hướng mô-đun, hỗ trợ Replay CPU trên `cache_v61`, cổng policy độc lập (M1 dừng sớm, M2 skip/margin, M3 chọn neo, `small_pool_exhaustive`), checkpoint ZIP nguyên tử chống đứt gánh 12h Kaggle (`checkpoints_zip/`), và **tự động chạy Test/đánh giá/xuất kết quả ở cell cuối cùng** cho cả `smoke` lẫn `full`.

Mặc định của các notebook V7 là `DATASET = 'circo'`. Toàn bộ dữ liệu ảnh/annotation giữ nguyên tại `notebook/ZSCIR/`.

---

## Cấu trúc thư mục

```text
configs/
  vare_v7.yaml                 # Cấu hình khóa backbone, revision, prompt, K, policy & time-budget
cer/                           # VARE-CIR V6.1 (đối chứng cố định & module dùng chung)
zscir/
  common.py, parallel.py       # Tiện ích atomic/hash & phát hiện GPU
  data.py, metrics.py          # Dataset dataclass, mAP/R@K/Subset@K & cluster bootstrap
  circo.py, cirr.py            # Loader chuẩn CIRCO, CIRR (kèm export_cirr_test1)
  fashioniq.py, genecis.py     # Loader chuẩn FashionIQ, GeneCIS (giữ crop_attribute)
  vare_v7/                     # VARE-CIR V7 (config, cache, retrieval, verify, policy, expansion, evaluate, runner)
baseline/
  clip_slerp.py                # Nội suy cầu SLERP dùng chung cho Stage 2 & Rocchio
tools/
  dataset_workflow.py          # Tải, kiểm tra & đóng gói 4 bộ dữ liệu (gồm CIRCO test.json)
notebook/
  01_Prepare_Datasets.ipynb    # Chuẩn bị dữ liệu
  02_Dataset_EDA.ipynb         # EDA dữ liệu
  CER_CIR_Pilot_Kaggle.ipynb   # Notebook V6.1 đối chứng
  VARE_V7_Replay.ipynb         # V7 Replay CPU trên cache_v61 (mặc định circo)
  VARE_V7_Live.ipynb           # V7 Live Kaggle T4x2 + rolling ZIP + Auto-Test cuối (mặc định circo)
docs/
  data.md                      # Nguồn và cấu trúc 4 bộ dữ liệu
tests/                         # Bộ kiểm thử CPU cho V6.1, V7, dataset workflow & notebooks
```

---

## Chạy nhanh

### 1. Chuẩn bị & kiểm tra dữ liệu
- Chạy [01_Prepare_Datasets.ipynb](notebook/01_Prepare_Datasets.ipynb) và [02_Dataset_EDA.ipynb](notebook/02_Dataset_EDA.ipynb). Chi tiết xem [docs/data.md](docs/data.md).

### 2. V7 Replay trên CPU (đối chứng `cache_v61`)
- Mở [VARE_V7_Replay.ipynb](notebook/VARE_V7_Replay.ipynb) hoặc chạy CLI:
  ```bash
  python -m zscir.vare_v7.runner replay \
    --v61-cache-dir <path/to/cache_v61> \
    --data-dir notebook/ZSCIR/data/circo \
    --out-root <path/to/out>
  ```

### 3. V7 Live trên Kaggle T4×2 (kèm rolling `checkpoints_zip/` & Auto-Test cuối)
- Mở [VARE_V7_Live.ipynb](notebook/VARE_V7_Live.ipynb) (`DATASET = 'circo'`, chọn `MODE = 'smoke'` hoặc `'full'`, chọn `POLICY` như `'v61_k80'`, `'m2_margin'`, `'m1_m2'`).
- Trong khi chạy, notebook định kỳ ghi đè nguyên tử `<dataset>_<split>_<policy>_checkpoint_latest.zip` trong `checkpoints_zip/` và dừng sạch trước giới hạn 12h Kaggle (`MAX_RUN_MINUTES = 640`).
- **Cell cuối cùng (Cell 4)** tự động chạy `autotest` cho cả `smoke` lẫn `full`:
  - `circo`: chấm Val, tự động chạy `annotations/test.json` (10 query ở `smoke`, 800 query ở `full`) tái dùng index COCO, xuất `circo_test_predictions.json` + `circo_test_submission.zip`.
  - `fashioniq` / `genecis`: đánh giá đủ các nhóm, tính Macro Avg và cluster bootstrap 10.000 lần.
  - Đóng gói & kiểm tra toàn vẹn `<dataset>_<mode>_<policy>_final_bundle.zip` trong `checkpoints_zip/`.

### 4. Kiểm thử CPU
```bash
python -m unittest discover -s tests
```
