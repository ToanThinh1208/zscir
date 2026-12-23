# Chấm mù kết quả ZSCIR

Dùng một trong năm notebook. Mỗi notebook đã chứa toàn bộ code chấm và tải đúng phiên bản ZSCIR khi chạy mô hình. Không cần tải tệp Python riêng.

## Lần đầu trên Kaggle hoặc Colab

1. Giữ notebook và Output ở chế độ riêng tư. Chỉ xuất và chia sẻ ảnh khi bạn có quyền sử dụng. Chọn dataset, bật Internet và GPU, đặt MODE = "smoke" hoặc "full". HUMAN_EVAL = True bật bước xuất phiếu sau Cell 4. Đặt False để bỏ qua xuất ảnh và gói chấm. Pipeline gốc vẫn có thể tạo phiếu nội bộ cho CIRR pilot/full.
2. Chạy Run All. Sau Cell 4, lưu PRIVATE_owner.zip và hai gói rater1.zip, rater2.zip trước khi tắt phiên. Mỗi giai đoạn có thư mục mới. Gói PRIVATE chứa ảnh, khóa giải mã và phiếu, chỉ người điều phối giữ. Không gửi ZIP benchmark, thư mục chạy, log hay notebook đã lưu output cho người chấm.
3. Mỗi người chỉ nhận ZIP của mình. Giải nén, mở CSV UTF-8 và ảnh trong images/. Tên tệp là mã trong cột reference hoặc candidate cộng đuôi .png. Chỉ sửa cột conditions hoặc label. Giữ nguyên các cột khác và lưu CSV UTF-8. Trả riêng phiếu đã điền cho điều phối viên.

## Tiếp tục bằng CPU, kể cả sau khi Kaggle khởi động lại

Chạy đúng hai cell có tiêu đề HUMAN REVIEW và TIẾP TỤC CHẤM. Không cần chạy Cell 0–6. Trong cell TIẾP TỤC CHẤM, đặt OWNER_ZIP trỏ đến PRIVATE_owner.zip mới nhất và FORMS trỏ đến các CSV trả về theo mẫu trong cell. Mỗi lần nhập phiếu tạo thư mục mới. Tải gói PRIVATE mới nhất và cập nhật đường dẫn cho lần tiếp theo. Không nhập lại phiếu của giai đoạn cũ.

- conditions — hai người độc lập ghi các yêu cầu tường minh trong câu lệnh, cách nhau bằng |. Ghi - nếu không có điều kiện nào, bỏ trống nghĩa là chưa chấm.
- consensus — điều phối viên đối chiếu hai phiếu conditions đã nhận rồi điền một danh sách thống nhất. Không đưa đáp án chuẩn hay tên phương pháp vào phiếu.
- ratings — mỗi người độc lập đánh giá từng ảnh ứng viên theo từng điều kiện bằng pass, fail hoặc unclear. Ảnh trùng trong một truy vấn chỉ xuất hiện một lần.
- adjudication — nếu có bất đồng, người thứ ba điền nhãn vào adjudication.csv. Không có bất đồng thì tự bỏ qua.
- done — tải human_summary.zip chứa status.json và human_metrics.csv. Báo cáo tổng hợp này tách riêng, không tự sửa ZIP/Excel đã tải trước khi chấm. Khi không đủ điều kiện tính delta, trạng thái có thể là undefined.

## Đọc kết quả

Smoke dùng toàn bộ 10 truy vấn. Full lấy tối đa 300 truy vấn bằng seed của lần chạy, CIRCO val có 220. Khi có P-count, đối chứng là P-count. Khi thiếu, dùng B4 và ghi rõ comparator. Delta là tỷ lệ mất điều kiện của P trừ tỷ lệ của đối chứng trong số truy vấn mà B0 đạt ít nhất một điều kiện. Giá trị âm có lợi cho P. Dòng primary chỉ tính fail, dòng pessimistic tính cả unclear. Kappa đo đồng thuận trước phân xử.

Chỉ CIRR full với đầy đủ 4.181 truy vấn, mẫu 300, seed 17, P-count và ít nhất 10.000 lượt bootstrap mới xét H2. Các trường hợp còn lại dùng để thăm dò, H2 = not_tested. Không dùng phiếu giả làm kết quả nghiên cứu.
