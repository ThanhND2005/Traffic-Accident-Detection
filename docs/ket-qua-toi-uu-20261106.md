# Kết quả tối ưu nhận diện tai nạn và hướng dẫn train Kaggle

Ngày 06/11/2026. Báo cáo thay đổi phần mềm; chưa phải kết quả accuracy sau train thực tế.

## 1. Kết quả hiện tại

Đã tiếp tục trên source hiện có, giữ các thay đổi và checkpoint trước đó. Toàn bộ 41 kiểm thử PASS trong 8,83 giây, gồm detector, tracking, pipeline, dữ liệu, cảnh báo và train thử LSTM/X3D trên dữ liệu tổng hợp. Có 53 cảnh báo deprecation từ PyTorch/PyTorchVideo, không có test thất bại.

Chưa train lại đầy đủ trên Kaggle, chưa có số đo held-out chứng minh recall/F1 đã tăng. Cấu hình mặc định vẫn là baseline luật; phải bật các nhánh học máy với checkpoint đã train đúng schema. Không dùng kết quả kiểm thử phần mềm làm accuracy tai nạn.

X3D hiện có thể tạo cảnh báo toàn cảnh ngay cả khi không có cặp track, cần thiết cho một xe máy tự ngã hoặc mất tracking. Việc nhận diện chính xác cần nhãn tai nạn xe máy đủ đa dạng. Cảnh báo toàn cảnh không tự định vị xe gây tai nạn.

## 2. Những thay đổi đợt này

| File | Vấn đề | Cách sửa |
|---|---|---|
| src/training/data.py | Cắt video dương dài ngẫu nhiên có thể lấy cảnh bình thường nhưng giữ nhãn tai nạn | Thêm event_start_sec/event_end_sec; cửa sổ dương chứa onset và phần diễn biến sự cố |
| src/training/data.py | Video dài chỉ có nhãn cấp video không đủ để biết tai nạn ở đâu | Dừng sớm yêu cầu timestamp hoặc cắt clip đúng nhãn |
| src/training/data.py | Hai cách viết đường dẫn có thể trỏ cùng video ở hai split | Kiểm tra leakage theo resolved_path |
| src/training/train.py | Batch cuối ngắn bị tính gradient quá lớn trong accumulation | Chuẩn hóa gradient theo số mẫu thực trong nhóm |
| src/training/train.py | Resume không kiểm tra đủ cấu hình train | Thêm training_schema, batch_size, accumulation, workers vào metadata |
| src/detection/yolo_detector.py | ID lớp COCO có thể bỏ xe máy khi checkpoint fine-tune đổi thứ tự lớp | Lọc theo tên lớp checkpoint, hỗ trợ motorbike/motorcycle và names dạng dict/list |
| src/pipeline.py | Kiểm tra/render tên lớp giả định dạng dict | Dùng class_name và hỗ trợ list |
| configs/default.yaml | Bộ lọc class số cố định | Thêm class_names ưu tiên hơn classes |
| scripts/train_video.py | Thiếu CLI train độc lập | CLI dùng chung train_model với notebook |
| scripts/audit_video_manifest.py | Thiếu audit tổng hợp trước train | Kiểm tra nhãn thời gian, đọc video, split, hash trùng tùy chọn và coverage xe máy |
| scripts/package_kaggle.py | Tài liệu/script bổ sung có thể thiếu trong ZIP | Đóng gói toàn bộ docs/*.md và scripts/*.py |
| tests/test_event_sampling.py | Thiếu kiểm thử lỗi lấy mẫu và đổi ID lớp xe máy | Thêm 6 trường hợp regression |

Cửa sổ dương dài chứa thời điểm bắt đầu tai nạn và tối đa nửa cửa sổ diễn biến sau đó. Train thay đổi vị trí trong khoảng hợp lệ, validation dùng vị trí cố định. Clip ngắn hơn hoặc bằng clip_seconds giữ nguyên; người gán nhãn phải bảo đảm có tai nạn thật. Đây là phát hiện tai nạn, không phải dự báo trước va chạm.

Checkpoint resume cũ thiếu training_schema mới cần bắt đầu run mới. Checkpoint inference tương thích preprocessing vẫn có thể dùng để đo baseline. Không thay thế checkpoint cũ trong lượt này.

## 3. Dataset phù hợp nhất để thử

Không có nguồn duy nhất đã được chứng minh tốt nhất cho camera của bạn. Đây là thứ tự đề xuất theo mức phù hợp CCTV và xe máy; các nguồn chính thức đã được tra cứu.

| Ưu tiên | Nguồn chính thức | Vai trò | Điểm cần kiểm tra |
|---|---|---|---|
| 1 | [ACCIDENT](https://accidentbench.github.io/) và [repo](https://github.com/accidentbench/ACCIDENT) | Nhận diện tai nạn CCTV với nhãn thời gian, không gian và loại va chạm | Có 2.027 clip giám sát thực, có dữ liệu tổng hợp riêng; giữ official splits. Trang dự án có link Kaggle |
| 2 | [CADP](https://ankitshah009.github.io/accident_forecasting_traffic_camera.html) | Nhánh video và nhãn sự kiện CCTV | 1.416 clip, 205 có annotation không gian-thời gian đầy đủ. Nguồn giới hạn nghiên cứu/phi thương mại; không mặc định mọi clip đều có nhãn đầy đủ |
| 3 | [UIT-Drone4](https://zenodo.org/records/14862652) | Detector xe máy nhỏ và phương tiện Việt Nam | Có motorcycle/car/bus/pedestrian; ảnh drone, không phải dataset tai nạn. Images ZIP khoảng 36,9 GB, thử subset trước |
| Bổ sung | [DoTA](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) | Pretrain/ablation video bất thường | Dashcam khác CCTV. Không đổi tất cả anomaly thành collision; đọc category và timestamp gốc |
| Bổ sung | [DADA-2000](https://github.com/JWFangit/LOTVS-DADA) | Đa dạng tình huống tai nạn trước fine-tune CCTV | Dashcam; [bài báo](https://arxiv.org/abs/1904.12634) mô tả 2.000 clip, 54 loại. Cần bổ sung normal/hard negatives |
| Bổ sung | [TUMTraf-Accid3nD](https://portal.fis.tum.de/en/publications/towards-vision-zero-the-tum-traffic-accid3nd-dataset/) | Cao tốc, tracking và tai nạn đa phương tiện | Camera/LiDAR, OpenLABEL cần chuyển đổi; không phải lựa chọn chính cho xe máy đô thị |

Đề xuất: ACCIDENT + CADP cho nhánh sự cố; UIT-Drone4 kết hợp ảnh camera đích cho detector. Bổ sung CCTV Việt Nam có xe máy tự ngã, xe máy–xe máy, xe máy–ô tô, xe tải/xe buýt va chạm, che khuất, đêm/mưa. Phải thống kê tai nạn xe máy thực trong mỗi nguồn trước khi tải toàn bộ; chưa xác nhận coverage đủ mọi tình huống.

Hard negatives: dừng đèn đỏ, quay đầu, phanh không va chạm, hai xe giao cắt bị che khuất, xe dựng/đỗ, người cúi xuống, xe lớn chắn nhau, camera rung. Không tự gán tai nạn vì bbox chồng nhau hay xe máy nằm ngang.

Tải từ release/download của tác giả, giữ annotation/license/split gốc. Chưa tải dataset mới trong lượt này. Bản mirror Kaggle/Roboflow không tự động tương đương bản nghiên cứu. Không ghép ảnh rời thành video để học chuyển động. Không dùng dataset nhận diện phương tiện để khẳng định đã có nhãn tai nạn.

## 4. Chuẩn hóa annotation và chia dữ liệu

Dùng configs/video_manifest.example.csv. Đường dẫn tương đối tính từ DATA_ROOT; không mang đường dẫn Windows sang Kaggle.

~~~csv
clip_id,video_path,source_id,split,label,start_sec,end_sec,event_start_sec,event_end_sec,vehicle_type,camera_id,dataset
bike_crash_001,videos/crash001.mp4,recording_001,train,1,0,20,8.3,10.2,motorcycle,cam01,own_cctv
normal_001,videos/normal001.mp4,recording_002,train,0,0,30,,,motorcycle,cam01,own_cctv
~~~

Timestamp tính từ đầu file gốc. event_start_sec là lúc sự cố bắt đầu nhìn thấy, event_end_sec là cuối đoạn sự cố được gán nhãn, cả hai nằm trong start_sec/end_sec. Nhãn 0 để trống hai cột sự cố. Video nhiều sự cố: các hàng riêng, khoảng clip không lẫn nhãn, cùng source_id/split.

source_id theo recording gốc, không theo frame/crop. Các bản tải lại cùng vụ tai nạn ở nhiều dataset phải cùng nhóm. Hash chỉ phát hiện trùng byte; re-encode/crop cần đối sánh hình ảnh hoặc kiểm tra thủ công. Dành camera/vị trí chưa gặp cho test để kiểm tra tổng quát hóa.

Giữ split chính thức. Train/val/test cần cả positive và normal và nhiều vụ độc lập. Không lấy test tune threshold. Nên dành nhóm validation riêng cho calibration sau khi chọn checkpoint. Không dùng số frame để thay số vụ độc lập.

Importer SCAD hiện có chỉ tạo nhãn cấp video; phải bổ sung timestamp cho positive dài trước notebook 06. Lỗi yêu cầu event_start_sec/event_end_sec là chủ động, không phải lỗi môi trường. Audit cũ trong results/local_data_audit_20261105.json ghi các video SCAD khi đó là Git LFS pointer; cần tải dữ liệu video thật và audit lại trước train.

## 5. Chạy trên Kaggle

### 5.1 Chuẩn bị

1. Chạy python scripts/package_kaggle.py tại local. Giải nén results/traffic-accident-kaggle-code.zip và upload nội dung làm Kaggle Dataset mã nguồn.
2. Add Input mã nguồn, dataset, checkpoint/pretrained nếu offline; chọn GPU có sẵn. Pipeline mặc định dùng GPU 0, hai T4 không cộng VRAM.
3. Mở notebook 00 hoặc 04–09. Cell setup copy mã vào /kaggle/working/accident_project. Nếu không tự tìm thấy repo, điền CODE_DIR là thư mục chứa src/pipeline.py, configs, setup.py.
4. Giữ torch/torchvision CUDA sẵn có; cài requirements-kaggle.txt và editable package --no-deps bằng cell setup. Internet cần cho package/pretrained. Offline chuẩn bị wheels/checkpoint, đặt INSTALL_DEPS=False.
5. Kiểm tra torch.cuda.is_available(), GPU và environment.txt. X3D pretrained=True cần tải weights lần đầu. --no-pretrained dành cho kiểm thử, không nên dùng cho run chất lượng khi dữ liệu nhỏ.
6. Save Version có outputs; tải best.pt, last.pt, history.json, val_predictions.npz, environment.txt, YAML và audit. Chỉ ghi output vào working.

### 5.2 Audit dữ liệu

Chạy từ working repo sau setup:

~~~bash
python -m scripts.audit_video_manifest --manifest /kaggle/input/YOUR_DATA/video_manifest.csv --data-root /kaggle/input/YOUR_DATA --hash-files --output /kaggle/working/outputs/data_audit.json
~~~

Lệnh đọc mọi khoảng annotation để phát hiện truncation; hash đọc toàn file, có thể tốn thời gian. Giải quyết cảnh báo thiếu motorcycle trong val/test trước khi đưa kết luận về xe máy.

### 5.3 Detector phương tiện — notebook 04

Giữ person/pedestrian, motorcycle/motorbike, bicycle, car, bus, truck khi có nhãn tương ứng. Không dùng model accident-only làm detector tracking. Audit data.yaml và groups.csv như notebook.

Điểm khởi đầu: YOLO11s pretrained, imgsz 768, batch 8, epochs 80, patience 15, workers 2, AMP, cache=False. OOM giảm batch xuống 4/2. So 640/768/960 trên cùng val, xem recall xe máy nhỏ và VRAM/tốc độ; không mặc định càng lớn càng tốt.

Báo AP/recall từng lớp, không chỉ mAP tổng. Khi đổi taxonomy, sửa class_names trong config cho khớp tên checkpoint; nó được ưu tiên hơn class ID số. Thiếu annotation một lớp không đồng nghĩa đối tượng đó là background.

### 5.4 Nhánh video — notebook 06 hoặc CLI

Chạy smoke 1 epoch ở output riêng để kiểm tra GPU/VRAM/dữ liệu, sau đó run đầy đủ ở output khác:

~~~bash
python -m scripts.train_video --manifest /kaggle/input/YOUR_DATA/video_manifest.csv --data-root /kaggle/input/YOUR_DATA --output /kaggle/working/outputs/x3d_v3 --epochs 20 --batch-size 4 --accumulation 4 --workers 2 --crop-size 182 --num-frames 13 --clip-seconds 4 --max-hours 9
~~~

OOM: batch 2, accumulation 8 ngay từ đầu run. Resume giữ manifest, batch, accumulation, workers, epochs và schema:

~~~bash
python -m scripts.train_video --manifest /kaggle/input/YOUR_DATA/video_manifest.csv --data-root /kaggle/input/YOUR_DATA --output /kaggle/working/outputs/x3d_v3 --epochs 20 --batch-size 4 --accumulation 4 --workers 2 --resume /kaggle/input/YOUR_CHECKPOINT/last.pt
~~~

max-hours kiểm tra cuối epoch, không ngắt cứng giữa epoch; chừa thời gian lưu outputs. X3D dùng letterbox toàn cảnh, warm-up head 2 epoch rồi fine-tune backbone, BCE có pos_weight theo số mẫu, AMP, accumulation và chọn best theo val AP. Không thêm oversampling mạnh cùng pos_weight khi chưa đo tác dụng.

So crop_size 182 với 224 trong run riêng nếu xe máy nhỏ. Clip 4 giây là baseline, cần đánh giá cả tai nạn nhanh và tự ngã. Đổi clip_seconds phải bảo đảm sampling/annotation vẫn hợp lệ. Không đổi nhiều siêu tham số một lượt khi chưa có baseline.

### 5.5 Ghép mô hình, calibration và inference

Dùng vehicles_pipeline.yaml từ notebook 04, bật visual_x3d với best.pt mới. Notebook 06 có ví dụ xuất visual_pipeline.yaml; thay cấu hình đầu vào bằng vehicles_pipeline.yaml để giữ detector mới. allow_motion_only=False nếu chỉ muốn cảnh báo có nhánh hình ảnh hỗ trợ.

Notebook 09 dành cho detector vùng sự cố với bbox thật; thêm fallen_bike khi có nhãn đủ tốt. Notebook 05 LSTM tùy chọn, cần cặp xe va chạm đúng; không gán positive cho mọi cặp trong video dương.

Notebook 07 thu điểm trên video liên tục, tune threshold/dwell/cooldown, so X3D và fusion. Chọn theo recall xe máy, phương tiện khác, FAR/giờ và latency; kiểm tra constraint_met. FAR ≤2/giờ chỉ là mục tiêu, chưa phải kết quả đã đạt.

~~~bash
python -m src.pipeline --config /kaggle/working/outputs/calibrated_pipeline.yaml --video /kaggle/input/YOUR_TEST/test.mp4 --output /kaggle/working/outputs/test_alert.mp4
~~~

Đầu ra gồm video chú thích và JSON cảnh báo cạnh video. X3D toàn cảnh không tự định vị phương tiện gây tai nạn. Không lấy tất cả xe hiện diện làm xe tham gia sự cố; muốn nhãn loại xe theo từng event phải có liên kết đối tượng/annotation tương ứng.

## 6. Tiêu chí đánh giá đạt yêu cầu

Dùng notebook 07 hoặc scripts/evaluate.py trên test khóa: event precision/recall/F1, false_alerts_per_hour_normal, latency p50/p95, recall_by_vehicle motorcycle/car/bus/truck/bicycle. Nhóm thiếu sự cố test phải ghi chưa đủ dữ liệu.

So baseline luật, X3D, X3D + detector mới, X3D + fusion và tùy chọn detector sự cố trên cùng test. Tách xe máy tự ngã, xe máy va chạm, phương tiện khác. Video bình thường dài là bắt buộc để đo FAR; clip 4 giây không đủ.

## 7. Giới hạn kiểm chứng

41 test PASS trên môi trường local; train smoke dùng video tổng hợp, không đo accuracy tai nạn. Chưa chạy phiên Kaggle thật, chưa train thực tế mới và chưa đo held-out accuracy. Các tham số là điểm xuất phát, chưa phải tối ưu đã chứng minh. Dataset mới đã tìm nguồn nhưng chưa tải trọn bộ/chuyển annotation. Cần hoàn tất dữ liệu đúng nhãn và train/đánh giá theo các bước trên để xác nhận chất lượng thực tế.


### Xác minh bổ sung cuối lượt

Sau khi thêm audit CLI: 7/7 test trong tests/test_event_sampling.py PASS (bao gồm kiểm thử mới phát hiện video trùng nội dung giữa train và val). Toàn suite trước đó 41/41 PASS; tổng 42 trường hợp khác nhau đã được chạy thành công qua hai lượt. Đã kiểm tra cú pháp Python, schema/cú pháp 7 notebook Kaggle và --help của hai CLI mới. Không chạy lại train thực tế hoặc benchmark accuracy.
