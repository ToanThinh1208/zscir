# Đối chiếu với mã tác giả

## Hai câu hỏi thực nghiệm

1. Khi dùng chung encoder và bằng chứng theo kế hoạch v3, P cải thiện bao nhiêu so với B4 và các bản điều chỉnh R0–R4? Dùng bảng chính của pipeline Qwen. R1 áp dụng ngưỡng |cos| > 0.9995 của SLERP-TAT, chuẩn hóa đầu vào và dùng float64. Khi hai vector đối nhau triệt tiêu, dự án giữ tiếp tuyến xác định để tránh NaN. Hệ số theo dataset vẫn là cấu hình dự án.
2. Khi giữ nguyên hệ thống của từng tác giả, P chênh bao nhiêu trên cùng truy vấn? Dùng bảng riêng dưới authors/. Ghi checkpoint, prompt, số lượt gọi, dữ liệu phụ và chi phí từng hệ thống. Chênh lệch này bao gồm cả khác biệt backbone. Không điều chỉnh tham số trên tập đánh giá. Giữ riêng số công bố và điểm chấm lại.

## Chạy mã gốc

Xem URL, SHA và lệnh trong [authors.json](../config/authors.json). Các SHA xác định bản đã chọn, chưa chứng minh đó là bản tạo bảng trong bài. Mỗi repo cần môi trường riêng theo README, dữ liệu và checkpoint tương ứng. Chạy từ thư mục ZSCIR, dùng Python có cả phụ thuộc của wrapper và repo. Kiểm tra đường dẫn và tài khoản dịch vụ trước khi chạy vì có thể phát sinh phí. Không truyền khóa trong tham số vì lệnh được ghi log.

~~~bash
python -m zscir.authors fetch WISER
python -m zscir.authors verify WISER
python -m zscir.authors run WISER --step 1
python -m zscir.authors run WISER --step 2
~~~

| Tên CLI | Phạm vi |
|---|---|
| WISER | Hai script gốc chuẩn bị caption rồi suy luận, mặc định CIRCO. Kiểm tra start_config_circo.json trước khi chạy. |
| CIReVL | src/main.py, thêm --args và các cờ theo README, ví dụ --args --dataset fashioniq_dress --split val --dataset-path /data/FashionIQ --preload img_features captions mods --llm_prompt prompts.structural_modifier_prompt_fashion --clip ViT-B-32 |
| OSrCIR | src/demo.py với --args theo README. Ví dụ test trong repo không dùng để đối chiếu val. |
| LDRE | Bước 1–3 lần lượt tạo caption, suy luận và ensemble. |
| G-MIXER | Bước 1–3 chạy notebook dress, shirt, toptee bằng nbconvert. Cần ghép đúng ID và báo cáo riêng từng nhóm nếu so với bảng theo nhóm. |
| SLERP-TAT | Chỉ fetch và verify. Repo chỉ có hàm slerp, thiếu pipeline để tái tạo cả bài. |

CoRR chưa có nguồn tác giả được xác minh. Giữ R3 là bản điều chỉnh. Không gán nhãn native cho R3. Nếu cần sửa file tracked, giữ bản sửa ở checkout riêng và ghi rõ thay đổi. Wrapper kiểm tra HEAD và file tracked trước và sau lệnh, ghi log ở ../author_sources/logs. File thêm, môi trường, trọng số và nội dung API không được xác thực bởi Git.

## Chấm lại sau khi P đã evaluate

Xuất dự đoán trước khi xem nhãn. Dùng đúng split, ảnh, instruction và toàn bộ gallery như trong lock. Với JSONL, mỗi dòng có dạng sau, ID là chuỗi như trong lock/queries.jsonl.

~~~json
{"id":"q1","reference":"img0","ranking":["img2","img1"]}
~~~

Cần hoán vị đầy đủ sau khi bỏ ảnh tham chiếu. Riêng CIRCO chấp nhận 50 ảnh đầu sau khi bỏ reference. Có thể dùng format circo-map cho JSON dạng {"1":[32,71,5]} với đủ ID thực tế, ví dụ xuất từ query_ids và sorted_index_names_list ở validation WISER. Nếu reference nằm trong top 50 cần xuất sâu hơn. Không dùng submission test thay val. Nếu repo chỉ lưu điểm tổng hợp, cần thu ranking từ đầu ra trước bước tính điểm. Wrapper không tự trích xuất từ mọi notebook.

Tạo manifest.json cạnh rank.jsonl, thay các giá trị bằng SHA thực. Lấy commit từ log chạy và SHA256 bằng sha256sum. protocol_sha256 là hash của RUN/lock/locked.json. Người chạy chịu trách nhiệm xác nhận nguồn và split. Hash kiểm tra tính toàn vẹn, không chứng thực quá trình sinh ranking.

~~~json
{"method":"WISER","commit":"GIT_SHA","protocol_sha256":"LOCK_SHA256","predictions":"rank.jsonl","sha256":"RANK_SHA256","format":"jsonl"}
~~~

~~~bash
python -m zscir.authors compare RUN manifest.json
~~~

Kết quả RUN/authors/METHOD/SHA256/paired.csv nằm ngoài report và results.zip. Các giá trị trên thang 0–1, delta = P trừ baseline, khoảng 95% bootstrap ghép cặp theo ảnh tham chiếu. Trung bình theo truy vấn, không dùng thay trung bình ba nhóm FashionIQ. Với CIRCO dùng mAP, R@1 chỉ để chẩn đoán. Không diễn giải demo thành kết quả nghiên cứu.
