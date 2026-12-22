# Chấm mù H2

Dùng 120 truy vấn pilot hoặc mẫu ngẫu nhiên 300 truy vấn CIRR validation với seed 17. Mẫu được chọn trước khi đọc các quyết định trên từng truy vấn. Mỗi ảnh đầu ra khác nhau của B0 (A), P, P-count và B4 chỉ xuất hiện một lần trên một phiếu. Khóa giải mã nằm trong `human/private/`. Chỉ điều phối viên giữ thư mục này và kết quả truy hồi.

1. Sau Cell 4, chuyển riêng `human/rater1/conditions.csv` và `human/rater2/conditions.csv` cho hai người chấm cùng ảnh tham chiếu đã đổi tên. Mỗi người đọc chỉ dẫn và ghi độc lập các điều kiện tường minh vào cột `conditions`. Ngăn cách bằng ký tự `|`. Ghi `-` nếu không có điều kiện nào. Ô trống được hiểu là thiếu phiếu.
2. Đặt các tệp đã điền về đúng thư mục. Chạy lại bước đọc phiếu. Khi cả hai tệp đã đủ, điền danh sách thống nhất trong `human/consensus.csv`. Chạy lại để khóa danh sách và tạo `human/blinded.csv` cùng hai tệp `ratings.csv` trong hai thư mục riêng. Giữ nguyên các cột định danh và văn bản câu hỏi.
3. Cung cấp ảnh ứng viên theo mã ẩn danh cho hai người. Mỗi người điền riêng `label` bằng `pass`, `fail`, `unclear` hoặc `đạt`, `vi phạm`, `chưa rõ`. Không cung cấp điểm, tên phương pháp, đáp án chuẩn hoặc phán quyết VLM.
4. Chạy lại để lưu `human/ratings.csv` và tính đồng thuận, Cohen’s κ trước phân xử. Người thứ ba chỉ chấm các cặp bất đồng trong `human/adjudication.csv`. Chạy lại để cập nhật `report/tables/table_h2.csv`. Nếu còn thiếu, H2 giữ trạng thái pending. Không ghi đè phiếu cũ bằng cách khởi tạo lại.

Khi có quyền sử dụng ảnh, tạo bản cục bộ cho người chấm từ notebook sau Cell 4 trong phiên có dữ liệu. Hàm chỉ xuất ảnh tham chiếu cho tới khi danh sách điều kiện thống nhất đã khóa. Gọi lại sau bước 2 để xuất thêm ứng viên. Thư mục `human/` được loại khỏi ZIP.

```python
from zscir.human import export_images
print(export_images(ctx.root, ctx.data.gallery))
```

Để đọc lại phiếu, đặt `MEASURE_LIVE = False` và chạy lại Cell 0–6 bằng `MODE = "review"`, `RUN_DIR` trỏ vào thư mục kết quả đã khóa. Có thể dùng terminal trên CPU với cùng mã nguồn và các lô đã lưu.

```bash
python -m zscir.runner --mode review --run-dir /path/to/run
```

Mẫu số là số truy vấn A đạt ít nhất một điều kiện. Tính mất khi một điều kiện đó chuyển sang vi phạm. Dòng pessimistic tính thêm trường hợp chuyển sang chưa rõ. Tỷ lệ phục hồi xét từng cặp truy vấn và điều kiện A vi phạm rồi được sửa. Cột missed đếm ca P-count giữ mọi điều kiện ban đầu và sửa ít nhất một lỗi trong khi P không làm được cả hai. Khoảng tin cậy của chênh lệch P trừ P-count lấy mẫu lại theo cụm ảnh tham chiếu. Mẫu số bằng 0 được để trống.
