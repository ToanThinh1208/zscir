# ZS-CIR với Qwen2.5-VL-7B-Instruct

**Human Evaluation** · Năm notebook mặc định bật `HUMAN_EVAL = True` cho smoke và full. Giữ Output riêng tư. [Cách phát phiếu, lưu ZIP điều phối và tiếp tục trên CPU](docs/human-notebooks.md).

Xem [hướng dẫn chạy repo tác giả và chấm lại cùng Ours](docs/AUTHORS.md).
Dự án triển khai `Ke_hoach_chay_ZSCIR_v3.docx` và `Proposal_ZSCIR_v3.docx`. Mục tiêu chính là so sánh P chọn theo khả năng phục hồi và mất thuộc tính với B4 chọn theo độ rộng khoảng thắng. Hai phương pháp dùng chung mô tả, phản hồi, bộ xác minh và luật nhận. Cách chia bảy bước, khóa dữ liệu, chạy tiếp và tách đo trực tiếp tham khảo [voi-defer tại fb932346b00b](https://github.com/ToanThinh1208/voi-defer/tree/fb932346b00b).

## Chuẩn bị dữ liệu và EDA

1. Chạy [01 · Cài dữ liệu](notebook/01_Prepare_Datasets.ipynb) trên CPU với Internet. Đặt `DATASET` thành `cirr`, `circo`, `fashioniq`, `genecis` hoặc `all`. Mặc định chỉ tải CIRR. Chọn từng bộ khi dung lượng hạn chế. Notebook chỉ lưu ảnh vào môi trường của bạn. Xem [nguồn và cấu trúc](docs/data.md).
2. Chạy [02 · EDA](notebook/02_Dataset_EDA.ipynb) với cùng lựa chọn. Trên Kaggle, lưu output của 01, gắn bằng Add Input và điền `INPUT_ROOT` trỏ tới thư mục **data** chứa các bộ đã cài. Trên Colab, hai notebook mặc định dùng chung Drive. `VERIFY_IMAGES=False` chỉ đọc metadata, bỏ qua kiểm tra và hiển thị ảnh.
3. Chạy notebook GPU bên dưới. Đặt `DATA_DIR` vào **thư mục con** tương ứng nếu không dùng tự dò. Full cần thêm CIRR train khi chưa có pilot. Chỉ gắn các phiên bản dữ liệu muốn dùng.

Gốc mặc định là `/kaggle/working/ZSCIR` hoặc `/content/drive/MyDrive/ZSCIR`.

```text
data/{cirr,circo,fashioniq,genecis}/    ảnh, annotation, sources.json, checks/
eda/{cirr,circo,fashioniq,genecis}/     queries.csv, groups.csv, distributions.png, examples.png
```

## Bắt đầu với notebook GPU

Mỗi lần khởi tạo Cell 0, notebook tạo một log riêng trong `/kaggle/working/zscir_logs/` hoặc `MyDrive/ZSCIR/zscir_logs/`. Sau mỗi cell trong phần được ghi log, kể cả khi Python báo lỗi, notebook cập nhật `<dataset>_<mode>_<UTC>.zip` gồm console Python, trạng thái, thời lượng, cấu hình và bảng báo cáo đã có. Nếu kernel bị tắt đột ngột, ZIP giữ đến cell đã đóng gói gần nhất. Log thô nằm cạnh ZIP. Không thay thế `results.zip` hoặc thư mục cần để resume. Đây là pipeline zero-shot, không huấn luyện trọng số Qwen.


Mở [ZSCIR_Kaggle_Colab.ipynb](notebook/ZSCIR_Kaggle_Colab.ipynb) trên Kaggle hoặc Colab. Cell 0 tự động `git clone https://github.com/ToanThinh1208/zscir` (hoặc dùng thư mục repo sẵn có) nên không cần giải nén mã nguồn.

Notebook chỉ dùng **2 chế độ**, cả hai đều chạy trọn vẹn pipeline qua cả 7 cell:

1. **`MODE = "smoke"` (mặc định, `DATASET = "cirr" | "circo" | "fashioniq" | "genecis"`)**: chạy toàn bộ pipeline trên 10 truy vấn mẫu của bộ dữ liệu đã chọn với cấu hình nhẹ hơn (`bootstrap=500`, `random_seeds=2`, `shard_size=5`, `max_pixels=200704`, `max_new_tokens=256`, `core_only=True`, `extended=False`) để kiểm tra nhanh từ đầu đến cuối.
2. **`MODE = "full"` (`DATASET = "cirr" | "circo" | "fashioniq" | "genecis"`)**: chạy toàn bộ pipeline với cấu hình tối đa (`bootstrap=10000`, `random_seeds=10`, `shard_size=25`, `max_pixels=401408`, `max_new_tokens=384`, `extended=True`). Nếu chưa đặt `PILOT_RUN`, Cell 0 tự động chạy `dev` rồi `pilot` trên CIRR (có hỗ trợ resume) trước khi vào `full`. Bật `measure_live=True` trong `PRESETS["full"]` nếu cần đo trực tiếp cho H3.

Các chế độ rời (`check`, `demo`, `dev`, `pilot`, `review`, `posthoc`) vẫn dùng được qua CLI `python -m zscir.runner`. Chọn GPU T4 hoặc GPU NVIDIA tương thích và bật Internet khi chạy notebook trên Kaggle/Colab.

**Thay đổi giao thức** · Phiên bản `zscir-v3.1-qwen7b` dùng [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) cho mọi lượt gọi VLM. Mọi truy vấn ảnh và chữ tiếp tục dùng cùng một mô hình. Các kết quả, ngưỡng dev và quyết định pilot của bản 3B không dùng lại cho 7B. Các tệp cũ vẫn còn nguyên khi tạo lượt chạy mới.

Trọng số gốc gồm 5 shard, tổng khoảng 16,58 GB, trước khi lượng tử hóa. Dự trù tối thiểu khoảng 20 GB ổ đĩa trống riêng cho checkpoint và cache, ngoài dung lượng dữ liệu và kết quả. Lượng tử hóa NF4 hai cấp diễn ra khi nạp lên GPU. Phiên bản này giữ FP16, SDPA, một truy vấn mỗi lượt, 64–512 token thị giác mỗi ảnh, tối đa 384 token sinh. Không cần FlashAttention. Chiếm dụng bộ nhớ thực tế tùy GPU và phiên bản phần mềm. Nếu thiếu VRAM ở lượt viết lại, khởi động lại phiên sạch. Khi cần, hạ `max_pixels` xuống 200704 và chạy lại từ smoke cùng cấu hình mới. [Chi tiết kiểm tra 7B](docs/qwen7b.md).

Ba ca mô phỏng kiểm tra lần lượt P nhận M₂ ở λ ≈ 0,65 trong khi B4 giữ A, cả hai chọn F khi F cũng đạt hết điều kiện, và giữ A khi A = F. Không dùng bất kỳ số nào từ demo làm kết quả thực nghiệm.

Khi chuyển sang ảnh thật, chọn một GPU NVIDIA hỗ trợ NF4, ưu tiên T4, bật Internet để cài thư viện và tải hai checkpoint hoặc chuẩn bị cache tương ứng. Cấu hình tại Cell 0, kiểm tra `DATA_DIR` theo [hướng dẫn dữ liệu](docs/data.md). Kaggle mặc định dùng `/kaggle/input/<dataset>` và `/kaggle/working/zscir_runs`. Trên Colab, các lượt thật dùng `MyDrive/ZSCIR/data/<dataset>` và `MyDrive/ZSCIR/zscir_runs`. Nếu runtime yêu cầu khởi động lại sau cài thư viện, khởi động lại, đặt `INSTALL=False` khi đã cài đúng phiên bản rồi chạy từ Cell 0.

| Cell | Hàm dùng chung với CLI | Kiểm tra |
|---|---|---|
| 0 | setup_run | Đường dẫn module, mã phiên bản, tự kiểm tra ví dụ và provenance |
| 1 | lock_data | ID, ảnh giải mã được, split, manifest và nhãn tách riêng |
| 2 | build_evidence | Chỉ mục CLIP, q₀, C, q₁, điểm, khoảng thắng, ngưỡng dev |
| 3 | run_methods | Thứ hạng đầy đủ, phán quyết, P-stop trùng P |
| 4 | evaluate | Ghép nhãn sau khóa, chấm mù, chi phí nếu bật MEASURE_LIVE |
| 5 | verify_export | Đủ ID, bảng, hình, trạng thái giả thuyết, quyết định pilot |
| 6 | posthoc | Lỗi và độ nhạy, cập nhật gói results.zip |

Để dùng phiên bản mã đã sửa, đặt `PROJECT_DIR` tới thư mục chứa `zscir/`, `baseline/` và `config/` hoặc đổi `REPO_URL` tới repo/nhánh mong muốn.

## Thứ tự chạy trên ảnh thật

Mỗi chế độ tạo một thư mục riêng. Cell 0 và CLI in đường dẫn đầy đủ. Lưu cả thư mục, kể cả các lô nén và khóa, để chuyển sang bước kế tiếp.

| MODE | DATASET | Phạm vi và tham số |
|---|---|---|
| smoke | cirr | 10 truy vấn train để kiểm tra JSON, GPU, đường dẫn và chạy tiếp |
| dev | cirr | 40 truy vấn train để kiểm tra prompt, khóa phân vị 25/50/75 của độ chênh hai điểm đầu |
| pilot | cirr | 120 truy vấn train. Đặt DEV_RUN tới thư mục dev đã hoàn tất |
| full | cirr | 4.181 truy vấn validation. Đặt PILOT_RUN tới thư mục pilot có quyết định tiếp tục |
| full | circo, fashioniq, genecis | Chọn từng bộ, dùng lại PILOT_RUN. GeneCIS là phân tích bổ sung |
| review | Theo RUN_DIR | CPU, đọc lại phiếu và tổng hợp từ các lô đã khóa |
| posthoc | Theo RUN_DIR | CPU, chỉ đọc kết quả đã chấm và xuất phân tích bổ sung |

Smoke và demo tính phân vị nội bộ để thử mã. Pilot và full chỉ nhận ngưỡng từ dev qua khóa giao thức. Bộ chọn tự kiểm tra trước khi nạp mô hình. Nếu pilot có dưới 12 ca K ≥ 2 hoặc dưới 6 lần P và B4 chọn M khác nhau, dừng H1. Trên 30% nhãn chưa rõ hoặc chưa có nhãn VLM thì cần xem lại. Dưới 10 ca P-count làm mất thuộc tính theo người chấm dẫn đến cảnh báo H2 cần tập thử thách. Nếu thiếu phiếu, H2 ở trạng thái chờ. [Quy trình chấm mù và phân xử](docs/human.md) hướng dẫn cách cập nhật.

## Chạy từ terminal

Từ thư mục chứa README này, dùng Python 3.11 hoặc 3.12. Bộ kiểm thử CPU dùng mô hình giả lập, bao gồm bài thử ngắt phiên, kiểm tra sửa tệp, điều kiện pilot, đo bằng thiết bị giả lập và chấm mù.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
python -m zscir.runner --mode demo --out zscir_runs
```

Trên máy có CUDA và cặp torch/torchvision phù hợp, dùng các lệnh sau theo từng giai đoạn. Thay đường dẫn mẫu DEV và PILOT bằng thư mục đã in của lượt tương ứng. Đọc `pilot_decision.json` trước full.

```bash
python -m pip install -r requirements.txt
python -m zscir.runner --mode check
python -m zscir.runner --mode smoke --data data/cirr
python -m zscir.runner --mode dev --data data/cirr
DEV=/path/to/completed-dev
python -m zscir.runner --mode pilot --data data/cirr --dev-run "$DEV" --measure-live --core-only
PILOT=/path/to/completed-pilot
python -m zscir.runner --mode full --data data/cirr --pilot-run "$PILOT" --measure-live --core-only
python -m zscir.runner --mode full --dataset circo --data data/circo --pilot-run "$PILOT"
python -m zscir.runner --mode full --dataset fashioniq --data data/fashioniq --pilot-run "$PILOT"
python -m zscir.runner --mode full --dataset genecis --data data/genecis --pilot-run "$PILOT"
python -m zscir.runner --mode posthoc --run-dir /path/to/completed-run
```

Để chạy các nhánh bổ sung trong ma trận full, thêm `--extended` hoặc bật `EXTENDED`. Danh sách phương pháp cụ thể nằm trong [experiments.json](config/experiments.json). Đổi cấu hình thí nghiệm có thể làm thay đổi mã lượt chạy. Chọn một cấu hình và giữ nguyên trong chuỗi dev → pilot → full.

## Cách đọc kết quả

- `lock/` ghi SHA-256 mã nguồn, prompt, revision checkpoint, môi trường, manifest, query và nhãn. `index/` giữ ID và embedding L2. Cache chỉ mục chung nằm tại `_index/<hash>` cạnh các thư mục chạy. Đổi β vẫn có thể tái sử dụng chỉ mục.
- `shards/NNNN/` chứa JSONL và scores.npz theo thứ tự kho đã bỏ ảnh nguồn. `replay/NNNN/rankings.npz` lưu các hoán vị đầy đủ dưới dạng chỉ số vào gallery_ids.json. Khóa từng hoán vị là trường ranking trong predictions.csv. Các dự đoán giống nhau trong lô dùng chung một mảng. Các cặp câu phù hợp tạo D, còn toàn bộ C dùng khi xác minh.
- `replay/candidates.jsonl`, `verdicts.jsonl`, `scored.jsonl` lưu bằng chứng, kết luận theo điều kiện và kết quả từng truy vấn. `replay/resources.json` ghi chi phí tạo bộ nhớ đệm. B3 và P-random dùng 10 seed và được lấy trung bình trên từng truy vấn trước bootstrap.
- `report/tables/` tách kết quả điều chỉnh khỏi hai bảng mẫu dành cho mã gốc và số công bố. [R0–R4](docs/baselines.md) dùng cùng mô hình nền, R2–R4 là bản điều chỉnh. Không có số liệu tái lập của tác giả hoặc bảng Benchmark_ZSCIR.xlsx trong gói. `report/figures/`, `summary.md`, `checks.json` và `posthoc/` hỗ trợ kiểm tra cơ chế.
- `results.zip` chứa báo cáo, cấu hình, ID và nhật ký. Giữ riêng thư mục đầy đủ để resume và bảo vệ khóa giải mã trong `human/private/`. ZIP không chứa trọng số, ảnh dữ liệu hay phiếu cá nhân.

**H1** xét P trừ B4 trên toàn bộ CIRR validation. Cận dưới CI 95% phải dương. Hàng K ≥ 2 dùng để giải thích. **H2** so tỷ lệ mất thuộc tính P trừ P-count trên 300 truy vấn đã chấm độc lập, kèm số lần bỏ lỡ sửa đổi có lợi. **H3** cần P nhanh hơn P-all khi đo trực tiếp cùng GPU trên toàn bộ CIRR validation và cận dưới ΔR@1 lớn hơn −0,02. Dùng 10.000 bootstrap ghép cặp theo cụm ảnh tham chiếu, seed 17. Các tỷ lệ trong CSV có thang 0–1.

## Chi phí, chạy tiếp và giới hạn

Mặc định pipeline phát lại để so chất lượng. Chỉ bật `MEASURE_LIVE` hoặc `--measure-live` khi sẵn sàng trả chi phí chạy độc lập. Mỗi lượt live giữ mô hình và chỉ mục, sinh lại dữ liệu cần thiết từ đầu. Dùng 10 ảnh dự phòng ngoài tập ảnh tham chiếu đo, kèm chỉ dẫn mô phỏng để khởi động nóng. Đo ba lần, đồng bộ CUDA và đảo thứ tự phương pháp theo khối. `CORE_ONLY=True` ưu tiên B0, B2, B4, P, P-stop và P-all khi có trong ma trận. Tắt CORE_ONLY để đo nốt các phương pháp còn lại. Cần đủ mọi dòng live tương ứng để có dự toán toàn ma trận. Chi phí thực tế phụ thuộc phần cứng, độ dài đầu ra và số ứng viên. Các thời gian từng bước có thể lồng nhau, dùng cột seconds làm thời gian đầu cuối.

Mỗi lô mặc định 25 truy vấn. Chạy lại cùng cấu hình sau gián đoạn, pipeline chỉ bỏ qua lô khi ID, số hàng, khóa và hash khớp. Nếu thiết bị hay phiên bản thư viện đã đổi, giữ lượt cũ và chọn OUTPUT_DIR mới. Trên Kaggle, lưu output trước khi hết phiên, gắn lại làm Input và đặt PREVIOUS_OUTPUT tới thư mục zscir_runs cũ. Notebook chỉ sao chép các thư mục chưa có trong working. Trên Colab giữ trực tiếp trên Drive.

Checkpoint OpenCLIP ViT-B/32 laion2b_s34b_b79k và Qwen2.5-VL-7B-Instruct được ghim trong [default.json](config/default.json). Batch CLIP 32, VLM NF4 với FP16, tối đa 384 token sinh. Duyệt thủ công ngữ nghĩa của cặp đúng/sai trên dev vì kiểm tra cấu trúc JSON và đoạn trích không đảm bảo cặp đối lập đúng nghĩa. Nếu điều kiện không có cặp hợp lệ, giữ điều kiện để xác minh. Khi D rỗng dùng B4 trên đường bao. Riêng P-out không có độ rộng nên quay về B2 khi cần phân biệt nhiều ứng viên mà thiếu bằng chứng. Mọi lỗi có phương án dự phòng vẫn được tính trong mẫu số.

**Trạng thái bàn giao** · Đã chạy [Qwen2.5-VL-7B thật trên CPU](docs/qwen7b-cpu-check.json) bằng llama.cpp Q4_K_M với bộ chiếu Q8_0. Mô hình đã mô tả ảnh hai con mèo, trích yêu cầu đổi màu nền, viết lại với 4 ảnh và xác minh c1 là pass với 2 ảnh. Cả 56 kiểm thử tự động đã qua. Đã chạy demo và kiểm tra metadata bốn bộ. Máy thử không có CUDA nên chưa đo NF4 trên T4, chưa chạy benchmark ảnh thật và chưa có kết luận H1–H3.

[Xem bảng benchmark, xuất Excel và mở lại ZIP trên CPU](docs/benchmark.md)
