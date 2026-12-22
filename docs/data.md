# Chuẩn bị dữ liệu

Đặt `DATA_DIR` ở Cell 0 hoặc `--data` trỏ vào thư mục gốc của **một** bộ. Dùng ảnh từ nguồn có giấy phép phù hợp. Kho mã chỉ mang theo ba ca mô phỏng. Tệp [metadata-check.json](metadata-check.json) ghi số lượng và SHA-256 của danh sách ID truy vấn khi kiểm tra metadata chính thức với seed 17. Chưa kiểm tra ảnh thật trên máy phát triển.

| Bộ | Các đường dẫn bên trong thư mục gốc |
|---|---|
| [CIRR RC2](https://github.com/Cuberick-Orion/CIRR/tree/cirr_dataset) | `captions/cap.rc2.train.json`, `captions/cap.rc2.val.json`, `image_splits/split.rc2.train.json`, `image_splits/split.rc2.val.json`. Đường dẫn từng ảnh tính từ gốc đúng như trong JSON, thường là `train/…` và `dev/…`. Hai thư mục metadata cũng có thể nằm dưới `cirr/`. |
| [CIRCO](https://github.com/miccunifi/CIRCO) | `annotations/val.json`, `COCO2017_unlabeled/annotations/image_info_unlabeled2017.json`, `COCO2017_unlabeled/unlabeled2017/*.jpg`. Có thể bỏ tầng `COCO2017_unlabeled/` nếu hai thư mục ở ngay gốc. |
| [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq) | `captions/cap.<group>.val.json`, `image_splits/split.<group>.val.json`, `images/<ASIN>.png` hoặc .jpg, .jpeg. Thay group bằng dress, shirt và toptee. |
| [GeneCIS v0](https://github.com/facebookresearch/genecis) | `genecis/{focus_attribute,change_attribute,focus_object,change_object}.json`, `VG_100K/<id>.jpg`, `VG_100K_2/<id>.jpg` hoặc `vg/<id>.jpg` và `val2017/<id 12 chữ số>.jpg`. |

CIRR train có 28.225 truy vấn và 16.939 ảnh. Sau khi sắp theo ID chuỗi, bộ đọc xáo bằng seed 17, lấy 10, 40 rồi 120 truy vấn và loại ảnh tham chiếu đã dùng ở đợt trước. Mỗi đợt tìm trên toàn bộ split. CIRR validation có 4.181 truy vấn với 2.165 ảnh tham chiếu và 2.297 ảnh trong kho. Khi tính subset, lọc toàn bộ thứ hạng đã bỏ ảnh nguồn bằng `img_set.members`.

Với CIRCO, giữ trọn 123.403 ảnh COCO 2017 unlabeled và 220 truy vấn validation. Không truyền shared_concept hay gt_img_ids sang mô hình. AP@k chia tổng precision tại các hạng đúng cho min(k, số đáp án). Với FashionIQ, nối hai caption bằng “ and ”, tách kho theo nhóm và tính trung bình ba chỉ số nhóm với trọng số bằng nhau.

Với GeneCIS, khóa từng tập ứng viên theo mẫu. Ảnh COCO dùng toàn khung. Với Visual Genome, triển khai theo [hình học crop của tác giả](https://github.com/facebookresearch/genecis/blob/main/datasets/vaw_dataset.py) với dilation 0,7 rồi đệm đen thành hình vuông. ID của mỗi crop gồm ảnh và hộp. Một số mẫu lặp ảnh hoặc crop. Bộ đọc gộp các ID trùng hệt, loại ảnh tham chiếu khi truy hồi và sắp ID để ẩn vị trí ảnh đúng. Đây là khác biệt khi đối chiếu với phần mềm giữ cả bản sao. Báo riêng bốn tác vụ.

## Kiểm tra trước GPU

Đoạn sau chỉ cần môi trường CPU. Bỏ lời gọi cuối nếu chỉ có metadata. Khi chạy pipeline trên ảnh thật, Cell 1 luôn kiểm tra giải mã, băm nội dung ảnh và xuất danh sách lỗi trước khi lập chỉ mục.

```python
from pathlib import Path
from zscir.data import load_dataset, validate_images

ds = load_dataset("cirr", Path("data/cirr"), "smoke", seed=17)
print(ds.split, len(ds.queries), len(ds.gallery))
print(validate_images(ds, Path("missing_files.csv")))
```
