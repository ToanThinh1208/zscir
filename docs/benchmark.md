# Báo cáo từ kết quả ZSCIR

Trong notebook, Run All sẽ hiển thị bảng và hình sau khi xuất kết quả. File ZIP có đuôi
`_benchmark.zip` chứa bản gốc và thư mục `benchmark/` gồm Excel, CSV, hình PNG và LaTeX.
Có thể tải riêng Excel. Nếu muốn đối chiếu các bài báo, gán REFERENCE_XLSX trong cell
báo cáo tới Benchmark_ZSCIR.xlsx (tiêu đề ở hàng 6, sheet theo tên dataset và Nguon).
Các bài báo nằm riêng trong Reference và Sources. Không xếp hạng chung smoke, val và test.

## Xem lại trên CPU

Từ thư mục repo, với Python 3.11 trở lên, chạy

```bash
python -m pip install -r requirements-cpu.txt
python -m zscir.presentation.dashboard FashionIQ_results.zip --out reports --reference Benchmark_ZSCIR.xlsx
python -m zscir.presentation.dashboard CIRR.zip CIRCO.zip FashionIQ.zip GeneCIS.zip --out reports
```

Dùng ZIP kết quả gốc, mỗi dataset một lần, tên file riêng. Không dùng ZIP chứa ảnh.
Khi có nhiều ZIP, Benchmark_ZSCIR_runs.xlsx có một sheet cho mỗi dataset.
Không cần model hoặc GPU. Các tệp trùng tên trong thư mục đích sẽ được thay thế.

## Đọc bảng

Bảng chính ghi % với hai chữ số thập phân. Xanh lá và in đậm là cao nhất, gạch chân
là hạng hai theo giá trị chưa làm tròn. Mọi phương pháp đồng hạng được đánh dấu.
P có nền xanh ngọc. Ô đỏ báo số truy vấn có lỗi kể cả khi có dự đoán dự phòng.
Ô trống dữ liệu hiện dấu gạch ngang. L01, L02… là ID nội bộ của lần chạy.
FashionIQ dùng macro của ba nhóm, cảnh báo vàng nếu lệch trên 0,03 điểm.
GeneCIS chỉ tính Avg khi đủ cả bốn nhiệm vụ. CIRR bổ sung trung bình R@5 và Sub@1.
CIRCO dùng mAP. Comparison_pp ghi chênh lệch phương pháp trừ P theo điểm phần trăm.
Các bảng gốc giữ thang đo của pipeline, kể cả ablation ở R@1. Chỉ số Pareto sử dụng
các phương pháp có giây/truy vấn đo trực tiếp. Không suy ra tốc độ từ lượt gọi logic.
H1–H3 giữ nguyên trạng thái trong summary.json. Bảng chi tiết trong notebook giới hạn
200 dòng mỗi bảng, các tệp gốc trong ZIP giữ đủ dữ liệu.
