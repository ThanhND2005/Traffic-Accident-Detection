# Rà soát và tối ưu nhận diện tai nạn giao thông trên Kaggle

Ngày rà soát: **05/11/2026**. Mục tiêu: nhận diện tai nạn xe máy và các phương tiện khác từ CCTV, kiểm soát báo giả, có demo dùng được trên Kaggle.

## 1. Kết luận và phương án nên triển khai

**Ưu tiên chất lượng dữ liệu và đánh giá theo sự kiện trước khi tăng độ phức tạp mô hình.** Phương án khởi đầu phù hợp với dự án là:

1. YOLO11s nhận diện phương tiện + ByteTrack để theo dõi xe máy, ô tô, xe tải, xe buýt, xe đạp, người.
2. X3D-S fine-tune trên video thật, chạy định kỳ trên cửa sổ toàn cảnh; không phụ thuộc việc có hai xe đang được track hay không.
3. Lọc cảnh báo theo thời gian và vị trí/sự cố, cho chỉnh ngưỡng, số lần xác nhận, thời gian xác nhận và cooldown.
4. Thêm LSTM **chỉ khi có nhãn cặp phương tiện đúng và chứng minh được cải thiện trên validation**.
5. Thêm YOLO nhận diện vùng va chạm/xe ngã như một nhánh riêng khi có bounding box đúng. Không thay detector xe bằng detector chỉ có lớp tai nạn.

Đây là lựa chọn kỹ thuật cho giới hạn tài nguyên và mã nguồn hiện tại, **chưa phải kết luận mô hình nào đạt chất lượng tốt nhất sau thực nghiệm**. YOLO11s được giữ để giảm rủi ro thay kiến trúc đồng thời với sửa dữ liệu. Có thể so thêm YOLO11m hoặc mô hình mới hơn sau khi có benchmark ổn định.

Không thể cam kết nhận diện mọi tai nạn bằng chỉnh vài ngưỡng. Tai nạn bị che hoàn toàn, xe chỉ vài pixel, ngã xe rất ngắn hoặc miền camera khác dữ liệu train vẫn có thể bị bỏ sót. Nhánh toàn cảnh 182×182 cũng có thể làm mất chi tiết xe máy nhỏ; cần đo và bổ sung nhánh vùng sự cố độ phân giải cao hoặc nghiên cứu ROI có tiền xử lý train/inference đồng nhất.

## 2. Những vấn đề thực tế đã tìm thấy

| Vấn đề | Bằng chứng trong dự án trước khi sửa | Hệ quả |
|---|---|---|
| Chưa có video SCAD thật tại máy | 890 dòng train + 232 dòng test; toàn bộ 1.122 file được liệt kê đều là Git LFS pointer | Không đọc/train video được; cần tải LFS thật |
| LSTM dùng dữ liệu giả khi thiếu dữ liệu | Notebook 05 cũ tự tạo X_pos/X_neg bằng phân phối ngẫu nhiên | AUC cao trên dữ liệu này không đo khả năng nhận diện tai nạn |
| Fusion dùng điểm số giả | Notebook 07 cũ tự tạo điểm beta khi thiếu val_scores | Không dùng kết quả đó làm bằng chứng hiệu quả fusion |
| Sai đặc trưng LSTM | 15 chiều trong notebook 05 khác thứ tự/ý nghĩa so với src/features | Checkpoint có thể load nhưng suy luận sai |
| Checkpoint YOLO sự cố có tên lớp không rõ | yolo11s_accident_best.pt có names={0: '0'} | Code tìm accident/fallen_bike theo tên không hoạt động |
| Checkpoint thiếu provenance | LSTM ghi best_auc=1.0 ở epoch 1; X3D ghi best_val_auc=1.0 ở epoch 2 | Chưa xác minh được nguồn dữ liệu, split và khả năng tổng quát |
| Validation bị tạo từ test hoặc chia ngẫu nhiên frame | Notebook 09 cũ tự lấy test làm val, hoặc tách ảnh train ngẫu nhiên; ghi vào data.yaml nguồn | Rò rỉ đánh giá; lỗi quyền ghi trên Kaggle input |
| Cảnh báo dùng chung một bộ nhớ/cooldown | Gộp ứng viên không cùng vị trí, lấy một ứng viên điểm cao nhất mỗi frame | Có thể xác nhận sai hoặc bỏ sự cố đồng thời |
| Visual chỉ chạy khi quy tắc cặp xe kích hoạt | Xe tự ngã/track bị mất không tạo được cặp | Có thể bỏ sót đúng nhóm xe máy cần cải thiện |
| Evaluation ghép mọi cảnh báo sau onset | Không giới hạn thời gian kết thúc; không reset đầy đủ giữa video | Tăng TP giả và nhiễm trạng thái video trước |
| Báo tốc độ km/h với hằng số 0.05 m/pixel | Không có hiệu chuẩn camera | Tốc độ hiển thị không đáng tin |

Audit SCAD được lưu tại `results/local_data_audit_20261105.json`. Việc suy source_id từ tên file cho thấy 400 nhóm train, 113 nhóm test và không có giao nhau **theo quy tắc tên này**; vẫn cần đối chiếu video gốc để xác nhận.

Các checkpoint có từ trước **được giữ nguyên**, không train đè. Bản sao mã/notebook trước khi chỉnh nằm trong `temp/before_kaggle_review_20261105/`. Git đã có thay đổi trước phiên rà soát; các thay đổi trọng số xuất hiện trong git status không phải do lần sửa này tạo ra.

## 3. Dataset nên tìm và dùng vào đâu

| Ưu tiên | Dataset/nguồn chính thức | Dùng cho | Lưu ý |
|---|---|---|---|
| 1 | CCTV Việt Nam có quyền sử dụng và nhãn do bạn kiểm tra | Fine-tune cuối, validation camera đích, test xe máy | Cần xe tự ngã, xe máy–xe máy, xe máy–ô tô, xe tải/buýt; cả video không tai nạn |
| 2 | [TAD / TADBench](https://github.com/UnicomAI/UnicomBenchmark/blob/main/TADBench/README.md) | Video tai nạn từ giám sát, đặc biệt đường cao tốc | Trang chính thức có Google Drive/Baidu; thiên cao tốc, không thay thế tập xe máy nội đô |
| 2 | [CADP — paper](https://arxiv.org/abs/1809.05782), [repo tác giả](https://github.com/ankitshah009/CarCrash_forecasting_and_detection) | CCTV, dữ liệu tương tác và annotation phương tiện | Kiểm tra đủ annotation thời gian và vùng chưa gán nhãn; không coi mọi vùng không nhãn là background |
| 3 | [SCAD](https://github.com/WhoCares258/SCAD) | Baseline X3D nhanh, kiểm tra quy trình | Clip ngắn, độ phân giải thấp; có nguồn từ dataset khác, cần kiểm tra trùng khi phối hợp |
| 3 | [UIT-VinaDeveS22 trên trang nhóm](https://uit-together.github.io/datasets/), [bài báo](https://ctujs.ctu.edu.vn/index.php/ctujs/article/view/461) | Detector phương tiện trong điều kiện Việt Nam | Là dữ liệu phương tiện, không tự cung cấp nhãn tai nạn; cần kiểm tra taxonomy/annotation của bản tải |
| Bổ sung | [DoTA chính thức](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) | Học thêm diễn biến tai nạn, kiểm tra chuyển miền | Góc nhìn lái xe khác CCTV; không trộn rồi báo một chỉ số chung như thể cùng miền |
| Bổ sung | [DADA-2000 paper](https://arxiv.org/abs/1904.12634) | Nghiên cứu tai nạn từ góc nhìn người lái | Phù hợp bổ trợ; chưa phải ưu tiên cho camera cố định |
| Theo dõi | [STTAD](https://github.com/ZTR02/STTAD) | Annotation không gian và thời gian của tai nạn CCTV | Repo hiện mô tả ví dụ và lộ trình phát hành; không giả định đã tải được toàn bộ |

TAD README hiện có số tổng và số positive/negative không khớp phép cộng; phải thống kê từ bản tải thật, không chép số đó vào báo cáo. SCAD README nêu 513 clip trong khi split cục bộ liệt kê 1.122 clip; phải ghi rõ phiên bản và kiểm kê thực tế, không gộp hai con số. SCAD nêu sử dụng học thuật/phi thương mại; kiểm tra giấy phép từng nguồn trước khi đưa lên Kaggle công khai. [SCAD chính thức](https://github.com/WhoCares258/SCAD)

### Cách lấy dữ liệu

**SCAD:** ZIP GitHub không đảm bảo chứa nội dung LFS. Tải vào thư mục mới để giữ dữ liệu đang có:

```bash
git lfs install
git clone https://github.com/WhoCares258/SCAD.git /kaggle/working/SCAD
git -C /kaggle/working/SCAD lfs pull
git -C /kaggle/working/SCAD lfs ls-files
python -m scripts.prepare_video_manifest --scad-root /kaggle/working/SCAD --output /kaggle/working/video_manifest.csv
```

Cần Internet, Git LFS và quyền truy cập/quota từ bên lưu dữ liệu. Nếu LFS không tải được, dừng và lấy bản phát hành video thật từ nguồn; không train bằng file pointer. Script kiểm tra khả năng đọc video và chỉ chia validation từ official train; giữ official test riêng. Quy tắc source_id hiện bỏ hậu tố clip sau dấu gạch dưới: kiểm tra lại theo cách đặt tên thực tế.

**TAD/CADP/DoTA:** mở trang tác giả ở bảng trên → tải video/frames **cùng annotation và split** → thống kê số file đọc được → tạo manifest chuẩn → upload thành Kaggle Dataset riêng nếu giấy phép cho phép → Add Input. Với DoTA, tác giả cung cấp cả gói frames chia nhỏ; giữ thứ tự và FPS nguồn, không ghép ảnh ngẫu nhiên thành video.

**Roboflow/Kaggle:** tìm bằng các cụm `motorcycle fall CCTV`, `motorbike accident surveillance`, `traffic collision video temporal annotations`, `Vietnam traffic vehicle detection`. Đây là nguồn ứng viên cần audit, không phải đảm bảo chất lượng. Chỉ chọn sau khi xem ảnh/video và nhãn: có xe máy ngã thật không, bao nhiêu sự kiện độc lập, có normal/hard negative không, cùng nguồn có nằm ở nhiều split không, class `0` thực sự nghĩa gì. Không dùng số lượng ảnh quảng cáo để thay số vụ tai nạn độc lập. Dùng Kaggle Secrets hoặc biến môi trường cho API key; không lưu key vào notebook.

## 4. Chuẩn hóa dữ liệu để kết quả đáng tin

### Nhãn và đơn vị chia tập

- Detector phương tiện: person, bicycle, car, motorcycle, bus, truck; map rõ `motorbike` → `motorcycle` khi cần. COCO bus=5/truck=7, dataset 6 lớp thường bus=4/truck=5.
- Detector sự cố riêng: `accident`, `fallen_bike`, chỉ khai báo lớp có annotation thật. Nếu chỉ có accident, dùng dataset một lớp có tên đúng; không tự suy ra ngã xe.
- Nhánh video: mỗi đoạn được kiểm tra có label 0/1, khoảng thời gian, source_id. Clip positive cần chứa diễn biến sự cố; không gán cả video dài dương chỉ vì có một va chạm ở cuối.
- LSTM: chỉ cặp xe được xác minh là tham gia tai nạn mới dương. Không suy nhãn cặp từ nhãn toàn video.
- Chia theo video gốc/camera, rồi mới lấy frame/clip. Giữ các đoạn chồng lấn, crop, re-encode, phiên bản tải từ các dataset khác của cùng vụ trong cùng nhóm.
- Nếu kiểm tra khả năng tổng quát sang camera mới, giữ hẳn camera cho test. Validator hiện bảo vệ source_id/video_path; tính độc lập camera phụ thuộc cách bạn lập nhóm, không tự suy ra từ ảnh.
- Giữ test riêng; chỉ tối ưu ngưỡng/hyperparameter trên validation. Có thể thêm calibration riêng nếu đủ dữ liệu; luồng hiện dùng val và khóa test.

Mẫu định dạng nằm tại:
`configs/video_manifest.example.csv`, `configs/yolo_groups.example.csv`,
`configs/pairs.example.csv`, `configs/event_manifest.example.json`.
Đây là **ví dụ cấu trúc**, không có video thật đi kèm.

`groups.csv` dùng image_path tương đối với dataset root; split phải đúng train/val/test. Validator YOLO kiểm tra source trùng split, ảnh trùng hash giữa split, class ID, tọa độ, nhãn bị thiếu và lớp rỗng. Ảnh nền đã được người gán nhãn kiểm tra cần file .txt rỗng. Nó không chứng minh mọi bounding box đều đúng; vẫn cần kiểm tra trực quan.

### Bổ sung dữ liệu có tác động lớn nhất

| Nhóm | Nội dung cần có |
|---|---|
| Xe máy tự ngã | Trượt bánh, mất thăng bằng, xe đổ, không có xe thứ hai, rider bị tách khỏi xe |
| Va chạm xe máy | Xe máy–xe máy/ô tô/tải/buýt, nhiều mức kích thước, góc và che khuất |
| Phương tiện khác | Ô tô va chạm, xe tải/buýt, xe đạp, người tham gia giao thông |
| Hard negatives | Phanh ở đèn đỏ, dừng xe, quay đầu, chen chúc, đi sát, dựng xe nghiêng, camera rung, bóng/đèn pha |
| Điều kiện khó | Đêm, mưa, ngược sáng, camera cao/xa, nén mạnh, motion blur |

Mục tiêu thu thập ban đầu đề xuất: vài trăm **vụ xe máy độc lập**, nhiều nguồn camera, và hàng chục giờ video bình thường để đo báo giả. Đây là kế hoạch, không phải số dữ liệu đang có. Khi dữ liệu ít, giảm phạm vi tuyên bố và báo số mẫu từng nhóm; không biến hàng nghìn frame cùng một vụ thành hàng nghìn mẫu độc lập.

## 5. Thông số khởi đầu và cách chọn cấu hình tốt hơn

| Thành phần | Cấu hình đã đặt | Cách thử tiếp |
|---|---|---|
| YOLO vehicle train | YOLO11s, imgsz 768, batch 8, AdamW lr 0.001, 80 epoch, patience 15, workers 2, AMP | Smoke 1 epoch; OOM giảm batch; so 640/768/960 trên cùng val |
| Augmentation vehicle | mosaic 0.3, close_mosaic 10, mixup 0, flipud 0, fliplr 0.5 | Kiểm tra xe nhỏ; không dùng biến dạng quá mạnh |
| YOLO incident train | Mosaic 0, giữ ngữ cảnh va chạm | Tránh xáo bối cảnh khiến nhãn sự cố sai |
| Detection runtime | imgsz 640, conf 0.1, NMS IoU 0.6 | Notebook 04 xuất imgsz 768; đo recall/VRAM rồi dùng đúng cấu hình |
| ByteTrack | high 0.3, low 0.1, new 0.35, buffer 60, match 0.8 | Conf detector không cao hơn low nếu muốn tận dụng low-score association |
| X3D-S | 13 frame, 182×182, 4 giây, RGB/mean 0.45/std 0.225 | So 2.6/4 giây bằng train lại, lưu metadata; không đổi thời gian lúc demo tùy tiện |
| X3D train | batch 4, accumulation 4, backbone lr 1e-4/head 1e-3, 20 epoch, patience 5 | 2 epoch đầu warm-up head; AMP, gradient clipping, chọn best bằng PR-AUC |
| LSTM | 15D schema v2, hidden 64, 2 layers, dropout 0.3, seq 30, batch 64 | Chỉ train với annotation cặp; dùng đúng detector/feature pipeline |
| Visual inference | Một lần/0.5 giây, buffer chỉ giữ frame đã resize | So 0.25/0.5/1 giây trên latency/FAR; không lặp điểm cache thành bằng chứng mới |
| Cảnh báo | warning 0.60, high 0.85, ≥3 quan sát, ≥0.5 giây trong cửa sổ 1.5 giây | Notebook 07 quét threshold, k, dwell, cooldown và trọng số fusion thật |
| Cooldown | 5 giây cho cùng sự cố, kết hợp gộp theo thời gian/vị trí | Cảnh báo ở vị trí khác không bị chặn; scene score không xác định bbox |
| Demo | concurrency 1, stride 1, UI cập nhật tối đa khoảng 5 lần/giây | Đo trước khi tăng stride; việc bỏ frame có thể mất va chạm ngắn |

X3D-S chính thức có cấu hình 13 frame/182 pixel. Cửa sổ 4 giây và letterbox toàn cảnh là lựa chọn của dự án, khác ví dụ pretrained dùng sampling rate 6 ở 30 FPS; phải fine-tune và đánh giá với cùng tiền xử lý. [PyTorch X3D](https://pytorch.org/hub/facebookresearch_pytorchvideo_x3d/)

Các tùy chọn AMP, cache, resume, augmentation dựa trên API Ultralytics; giữ cache=False để hạn chế RAM/disk và dùng last.pt cho resume. Cần lưu phiên bản thư viện theo từng run. [Ultralytics training](https://docs.ultralytics.com/modes/train)

## 6. Chạy trên Kaggle từ đầu đến demo

Kaggle đã thông báo dừng P100 từ 15/09/2026; chọn **T4 x2**. Tài liệu notebooks có thể còn nhắc P100 cũ; ưu tiên thông báo mới. [Kaggle P100 retirement](https://www.kaggle.com/product-announcements/735239)

1. Upload mã nguồn được đóng gói trong `results/traffic-accident-kaggle-code.zip` thành Dataset mã nguồn; giải nén để thư mục có src/configs/scripts. Không upload venv, .git, temp, token hay checkpoint cũ không rõ nguồn.
2. Add Input dataset mã nguồn + dữ liệu đúng nhãn. Bật GPU và Internet cho bước cài/pretrained.
3. Import notebook 00 hoặc notebook cần chạy. Nếu tự tìm repo không thành công, điền CODE_DIR đúng thư mục có src/pipeline.py.
4. Chạy 04 nếu cần fine-tune detector phương tiện; có thể dùng COCO để dựng baseline trước.
5. Chạy 06 với video_manifest.csv thật. Dùng YAML từ 04 nếu muốn giữ detector fine-tuned; mặc định notebook 06 dùng detector COCO.
6. Save Version và lưu outputs. Phiên mới Add Input output phiên trước; sửa đường dẫn checkpoint tuyệt đối trong YAML. Không giả định /kaggle/working của phiên cũ còn tồn tại.
7. Chạy 07 trên video validation **liên tục** đã gán mốc sự kiện. Nếu chưa có video dài và normal footage, chưa thể đánh giá FAR/latency đáng tin.
8. Chạy 08: xuất video trực tiếp trước; sau đó RUN_APP=True. SHARE=True khi cần URL công khai tạm thời từ Kaggle. Chỉnh ngưỡng, xác nhận, cooldown, âm báo, ảnh bằng giao diện.
9. Nếu cần LSTM, chạy 05 với pair annotation rồi làm lại 07. Nếu cần nhánh sự cố định vị bbox/ngã xe, chạy 09 rồi ghép cấu hình và làm lại 07.

Kaggle mô tả giới hạn phiên và dung lượng output; kiểm tra quota/hardware thực tế trong tài khoản. Huấn luyện mới có checkpoint mỗi epoch, optimizer/scheduler/scaler và trạng thái RNG để resume; đặt khoảng 9 giờ cho X3D để chừa thời gian lưu, nhưng kiểm tra thời lượng epoch trước. Không hứa 80 epoch YOLO hoặc toàn dataset sẽ vừa một phiên. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

Kaggle không có webcam của máy cá nhân qua cv2.VideoCapture(0). Demo nên upload video. Link share của Gradio là link công khai tạm, cần phiên đang chạy và đường hầm mạng hoạt động; không phải hosting lâu dài. Đã có đường chạy trực tiếp xuất MP4 khi tunnel không dùng được. [Gradio share links](https://github.com/gradio-app/gradio/blob/main/guides/11_other-tutorials/understanding-gradio-share-links.md)

Chạy local từ repo:

```bash
python -m pip install -r requirements-kaggle.txt
python -m pip install --no-deps -e .
python demo/app.py --config configs/default.yaml
python -m src.pipeline --video path/to/video.mp4 --output results/annotated.mp4
```

Default hiện là **baseline quy tắc**, không dùng các checkpoint LSTM/X3D cũ. Nhánh được enabled mà thiếu/sai checkpoint sẽ báo lỗi, không chạy âm thầm với trọng số ngẫu nhiên.

## 7. Cảnh báo và đánh giá

Cảnh báo mới hỗ trợ nhiều ứng viên cùng frame nhưng mỗi frame chỉ là một quan sát cho cùng sự cố. Dùng cửa sổ thời gian theo FPS video, không gộp vị trí xa, không nâng lên CRITICAL chỉ vì có ba xe. CRITICAL thể hiện ngưỡng điểm cao hơn, **không phải ước lượng thương tích hay mức nghiêm trọng vật lý**. Score chưa phải xác suất được hiệu chuẩn xác suất.

Scene classifier chỉ nói có dấu hiệu sự cố trong cảnh, không trả vị trí xe tai nạn. Nhật ký scene có tracks/bbox rỗng; không tự vẽ một bbox giả. Nhánh incident riêng có bbox. Không nên bật mọi nhánh báo độc lập ngay: có thể phát hai cảnh báo scene và localized cho cùng vụ; phải đo trong ablation, cân nhắc gộp chéo nhánh theo dữ liệu và chọn cấu hình ít báo lặp.

Đánh giá cuối cần:

- Precision/recall/F1 theo **sự kiện**, ghép một-một có cửa sổ thời gian hữu hạn; không cho một cảnh báo 90 giây sau cứu một vụ lúc 10 giây.
- FAR/h riêng trên video **bình thường liên tục**, ghi rõ tổng số giờ. FAR trên toàn bộ video được báo riêng.
- Độ trễ p50/p95 từ onset đến lần xác nhận đầu; số vụ bị bỏ sót vẫn nằm trong recall. Không có TP thì latency là null.
- Recall riêng motorcycle/car/bus/truck/bicycle; tách xe máy tự ngã và va chạm nếu nhãn đủ.
- Chia ngày/đêm, mưa, kích thước vật thể, camera mới; công bố số sự kiện mỗi nhóm.
- FPS end-to-end, VRAM tối đa và độ trễ giao diện trên T4 thực tế; không lấy FPS model đơn lẻ làm FPS app.
- Nếu có nguồn lực, bootstrap theo source_id để có khoảng tin cậy; không bootstrap các frame chồng lấn như mẫu độc lập.

Notebook 07 thử X3D đơn lẻ/weighted fusion với điểm thật; chọn recall lớn nhất trong ngân sách FAR. Nếu không đạt ràng buộc, file calibration.json ghi constraint_met=false; không được báo đã đạt mục tiêu. Chưa triển khai học MLP mới vì cần đủ dữ liệu thật riêng cho việc fit fusion.

X3D cần khoảng 4 giây để nạp cửa sổ đầu tiên sau khi bắt đầu video; xác nhận 3 lần ở cadence 0.5 giây cần thêm thời gian. Latency steady-state khác thời gian warm-up này. Các video chỉ dài 4 giây không đủ kiểm tra toàn bộ quy trình cảnh báo.

## 8. Những việc đã chỉnh sửa

- [x] Viết lại notebook 00, 04–09 để dùng mã chung, dữ liệu thật, đường dẫn rõ và checkpoint đúng schema.
- [x] Gắn thông báo lịch sử cho 01–03; không dùng ví dụ/fallback làm số đo chất lượng.
- [x] Thêm src/training cho manifest, YOLO audit, video dataset, train/resume, trích motion và event metrics/calibration.
- [x] Bỏ silent fallback của YOLO/X3D, bỏ tải LSTM strict=False, chặn checkpoint không đúng schema khi bật runtime.
- [x] Dùng X3D logits + BCEWithLogitsLoss trong AMP, sigmoid một lần khi inference; lưu metadata số frame/kích thước/thời lượng.
- [x] Đồng nhất 15 đặc trưng LSTM; dùng kích thước frame thật và hiệu chỉnh chênh lệch frame/FPS trong đạo hàm.
- [x] Chạy nhánh visual định kỳ khi không có cặp xe; thêm kiểm tra single-track và incident detector riêng.
- [x] Lọc nhiều ứng viên theo sự cố, reset trạng thái giữa video, cập nhật FPS đúng, bỏ độ tin cậy tăng giả theo số xe.
- [x] Sửa evaluation một-một, giới hạn thời gian ghép, FAR normal footage và recall theo loại phương tiện.
- [x] Demo chỉnh cảnh báo, âm báo tùy chọn, ảnh chứng cứ, export MP4 H.264/JSON/CSV; concurrency=1, share opt-in.
- [x] Tắt hiển thị km/h mặc định khi chưa hiệu chuẩn camera.
- [x] Sửa package discovery setup.py; thêm requirements-kaggle.txt, mẫu manifest và công cụ đóng gói mã.
- [x] Giữ checkpoint/dataset cũ; sao lưu trước khi chỉnh; ghi rõ báo cáo số liệu cũ chưa có bằng chứng xác minh.
- [x] Thêm regression tests cho rò rỉ nguồn, pointer, checkpoint lỗi, sự cố độc lập, FPS, temporal evidence, event matching và train/inference.

## 9. Những việc còn phải thực hiện theo thứ tự

- [ ] Tải video SCAD thật qua Git LFS hoặc nguồn phát hành, xác minh số lượng và decode; không dùng pointer.
- [ ] Lập bảng dataset/version/license/source URL; tải TAD/CADP phù hợp và kiểm tra phần annotation còn thiếu.
- [ ] Thu thập/gán nhãn thêm xe máy tự ngã, va chạm xe máy và hard negatives đúng camera đích.
- [ ] Chuẩn hóa classes; sửa nhãn lớp 0 của checkpoint/dataset sự cố từ nguồn gốc, rồi train lại; sửa YAML một mình không sửa model.
- [ ] Dedupe theo sự kiện/camera giữa các dataset; kiểm tra ngẫu nhiên tối thiểu vài chục video và nhiều ảnh mỗi lớp.
- [ ] Chuẩn bị manifest và groups.csv; giữ test chưa dùng, có đủ positive/negative trong train/val.
- [ ] Smoke train một epoch trên T4; ghi versions, batch, VRAM, thời gian/epoch; sau đó train detector/X3D.
- [ ] Nếu dùng LSTM: xem preview track, gán pairs.csv, trích feature v2 và train lại.
- [ ] Tạo validation dài có onset và normal hours; chạy notebook 07, phân tích lỗi xe máy trước khi tăng model.
- [ ] Khóa cấu hình tốt nhất dựa trên recall/FAR/latency; test một lần trên nguồn chưa thấy.
- [ ] Chạy demo Kaggle bằng video thật, kiểm tra tiếng báo và khả năng dùng tunnel.
- [ ] Ghi kết quả thật vào results_report.md, đính kèm manifest hash, checkpoint, config, log và output.
- [ ] Nếu chưa đạt: hard-negative mining từ các báo sai, sửa nhãn và bổ sung đúng failure mode; mới xét model lớn hơn/ROI/video backbone khác.

## 10. Giới hạn xác minh của lần sửa này

Đã kiểm thử tại Windows/CPU: unit/regression tests, X3D forward thật, vòng train X3D nhỏ và checkpoint inference, LSTM train/resume, Gradio build và generator xuất H.264/JSON/CSV. Dữ liệu tổng hợp trong tests chỉ kiểm tra phần mềm, **không tạo benchmark tai nạn và không được đưa vào checkpoint chính thức**.

Chưa train lại trên dữ liệu tai nạn thật, chưa chạy phiên Kaggle/T4, chưa đo recall xe máy thực tế hoặc FAR trên camera dài. Không có cơ sở tuyên bố AUC/F1/recall hoặc FPS mới đã đạt mục tiêu. Các bước còn lại ở mục 9 là phần cần dữ liệu thật và một phiên Kaggle có GPU.
