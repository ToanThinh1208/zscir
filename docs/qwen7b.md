# Kiểm tra Qwen2.5-VL-7B

Đây là phiên bản đa phương thức nhận ảnh và văn bản. Phần chính của dự án dùng Transformers và bitsandbytes. Mỗi lần chạy mới ghim repo và revision trong `config/default.json`. Không đưa tệp trọng số vào ZIP.

| Thuộc tính | Cấu hình GPU |
|---|---|
| Mô hình | Qwen/Qwen2.5-VL-7B-Instruct |
| Revision | cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| Lớp mô hình | Qwen2_5_VLForConditionalGeneration |
| Lượng tử hóa | NF4 4-bit, double quantization, tính toán FP16 |
| Thiết bị | cuda:0 với SDPA |
| Giới hạn ảnh | 50.176–401.408 pixel mỗi ảnh |
| Lượt viết lại | Ảnh tham chiếu và ba ảnh phản hồi |
| Giải mã | Greedy, một beam, tối đa 384 token mới |

## Thử trên GPU

Chạy `python -m zscir.runner --mode check` hoặc chọn `MODE = "check"` trong notebook. Hệ thống tải hai checkpoint, kiểm tra mô hình ở 4-bit, kích thước biểu diễn chữ 3.584 và 28 lớp. Sau đó VLM mô tả yêu cầu đổi nền đỏ sang xanh dương. OpenCLIP xếp ba ảnh đơn sắc theo mô tả. VLM viết lại khi thấy bốn ảnh rồi xác minh ảnh đầu với ảnh gốc. Bộ kiểm tra yêu cầu C khác rỗng, phán quyết đủ ID và số token ảnh dương. Xem `raw`, `q0`, `q1` và `verdict` để đánh giá nội dung. Trạng thái ok chỉ xác nhận luồng kỹ thuật.

`gpu_check.json` lưu ở OUTPUT_DIR. Khi chạy check trên Colab, mặc định dùng thư mục phiên cục bộ. Các lượt chạy dữ liệu thật dùng Drive. Trên Kaggle, bật Internet trong Settings để tải từ Hugging Face lần đầu. Nếu dùng cache lưu sẵn, cần có đúng revision của Qwen lẫn OpenCLIP.

## Kiểm tra phụ trên CPU

Máy không có CUDA có thể kiểm tra riêng VLM bằng [bản GGUF của ggml-org](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/tree/508edd0afaa66bb9e9f40587acc2184f02daf1f6). Cần `llama-server` hỗ trợ đa phương thức và hai tệp sau trong cùng thư mục.

- `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf`
- `mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf`

```bash
python -m pip install -r requirements-cpu.txt
python tools/check_gguf.py --server /path/to/llama-server --weights /path/to/gguf --photo /path/to/sample.png
```

Thông số `--photo` tùy chọn thêm một lượt mô tả ảnh. Công cụ kiểm tra SHA-256 hai tệp, khởi động tiến trình chỉ trên máy cục bộ, chạy ba yêu cầu đa phương thức với prompt của dự án rồi dừng tiến trình. Kết quả lưu tại `zscir_runs/gguf_check.json`. Trên CPU, ba ảnh phản hồi có thứ tự cố định, không chạy OpenCLIP. Bản Q4_K_M dùng bộ chiếu ảnh Q8_0, giới hạn 128 token ảnh và không dùng để đo H1, H2 hoặc H3. Không dùng thời gian CPU để ước tính kết quả T4.

## Các lỗi đã xử lý trong lượt thử 7B

- Mô hình từng mô tả nền đỏ ban đầu dù yêu cầu đổi sang xanh. Prompt hiện đưa chỉnh sửa lên trước, yêu cầu mô tả trạng thái sau chỉnh sửa và trích nguyên văn điều kiện.
- Bộ chọn trước đây loại `blue background` và `red background` vì tên đối tượng nằm cuối. Cả hai cụm giờ được giữ khi có cùng đối tượng ở cùng đầu hoặc cùng cuối. Vẫn loại cặp đổi đối tượng, trùng nhau hoặc ghép nhiều thuộc tính.
- Khi chỉ có c1, mô hình từng sao chép cả c2 từ ví dụ trong prompt xác minh. Mẫu đầu ra nay lấy đúng ID từ điều kiện đã khóa. Thiếu hoặc thừa ID vẫn bị từ chối.

Trên CPU, llama.cpp dùng `response_format=json_object` để giới hạn cú pháp JSON. Trên GPU, Transformers dùng greedy decoding và kiểm tra JSON sau sinh. Hai backend có thể cho kết quả khác nhau. Việc kiểm tra trên CPU không đảm bảo VRAM, thời gian hay tỷ lệ JSON hợp lệ khi chạy trên GPU.
