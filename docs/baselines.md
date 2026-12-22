# Các đối chứng R0–R4

Các phép so này dùng chung OpenCLIP ViT-B/32 và kho ảnh hợp lệ của mỗi truy vấn. Bộ điều phối loại ảnh tham chiếu trước khi xếp hạng. Khi hai điểm bằng nhau, ID nhỏ hơn theo thứ tự chuỗi đứng trước. Tất cả các phương pháp trả đủ thứ hạng để có thể lọc nhóm CIRR sau suy luận.

Các dòng R là **bản điều chỉnh** cho cùng môi trường chạy theo mục 7.5 của proposal. Bảng tái lập của tác giả và bảng số công bố cần nguồn riêng. Đối chứng trực tiếp cho H1 là B4.

| Mã | Nội dung | Lượt VLM khi thành công | Ảnh đưa vào VLM |
|---|---|---:|---:|
| R0-image | Vector ảnh tham chiếu | 0 | 0 |
| R0-text | Vector chỉ dẫn gốc | 0 | 0 |
| R0-sum | Chuẩn hóa tổng hai vector đơn vị | 0 | 0 |
| R1 | [Slerp](https://arxiv.org/abs/2405.00571) từ ảnh tới chỉ dẫn, trọng số chữ 0,9 trên CIRR và 0,8 trên CIRCO, FashionIQ. Bỏ TAT | 0 | 0 |
| R2 | [CIReVL](https://arxiv.org/abs/2310.09291) dùng Qwen để mô tả ảnh, sau đó chỉnh chú thích trong một lượt chỉ có chữ | 2 | 1 |
| R3 | [CoRR](https://aclanthology.org/2026.findings-acl.1120/) dùng chung hai mô tả của P và trộn bằng Slerp từ t₁ tới t₀ với trọng số t₀ là 0,8 | 2 | 5 |
| R4 | G-MIXER dùng Qwen sinh mô tả, Include và Exclude trong một lượt | 1 | 1 |

R3 chỉ mô phỏng phần hợp nhất lịch sử sau một lần viết lại. Số lượt trong bảng bao gồm các lượt tạo mô tả khi phát lại. Với R2 và R4, lỗi sinh hoặc lỗi định dạng dẫn đến xếp hạng theo chỉ dẫn gốc. Trường `reason` ghi bước lỗi, loại lỗi và hành động dự phòng. Số lượt phản ánh các lần gọi đã thử.

## Cách tính R4

Theo [Lim và cộng sự, mục 3.2, công thức 5–6](https://arxiv.org/html/2604.14710v1#S3.SS2) và [notebook của tác giả ở bản 40b311b](https://github.com/maya0395/gmixer/blob/40b311bec2ce931b78bfa2b8ab88a7a26aaa5f2e/src/0_dress.ipynb), tại mỗi tỷ lệ chữ từ 0,70 đến 1,00 với bước 0,05, mô hình nội suy cầu từ ảnh tới mô tả đích. Giữ 100 ảnh có cosine lớn nhất ở mỗi tỷ lệ rồi hợp các danh sách và loại ID trùng. Với từng ảnh trong hợp, S là điểm lớn nhất **trong các danh sách đã chọn ảnh đó**.

Mã hóa chỉ dẫn gốc, Include và Exclude rồi tính điểm tương đồng tương ứng Sₘ, Sᵢₙ và Sₑₓ. Mỗi danh sách thuộc tính được nối bằng ` and `. Danh sách rỗng được mã hóa như chuỗi rỗng theo notebook tác giả.

```text
Δ = max(0, S − Sₑₓ) − max(0, S − Sᵢₙ)
điểm cuối = Sₘ + S + Δ
```

Xếp lại toàn bộ hợp theo điểm cuối. Để trả đủ kho theo yêu cầu của proposal, nối các ID còn thiếu theo thứ tự ở mức 1,00. Việc sinh lại bằng Qwen, lựa chọn top 100 cho mọi tập và cách bổ sung phần đuôi phải được nêu khi báo cáo.
