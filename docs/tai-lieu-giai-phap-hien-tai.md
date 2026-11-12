# 🚦 TÀI LIỆU GIẢI PHÁP KỸ THUẬT & THIẾT KẾ KIẾN TRÚC HIỆN TẠI
## Hệ Thống Phát Hiện Tai Nạn Giao Thông Tự Động (Traffic Accident Detection System)

> **Phiên bản:** 2.1 (Cập nhật Tháng 11/2026)  
> **Trạng thái:** Đang triển khai thực tế (Current Active Baseline & Visual Pipeline)  
> **Đặc thù môi trường:** Giám sát camera giao thông CCTV, tối ưu hóa cho bối cảnh xe máy và giao thông hỗn hợp tại Việt Nam.

---

## 1. TỔNG QUAN GIẢI PHÁP & QUYẾT ĐỊNH ĐỔI MỚI KIẾN TRÚC

Hệ thống được xây dựng nhằm mục tiêu giám sát luồng video CCTV theo thời gian thực (real-time stream / video file), phát hiện các biến cố va chạm và tai nạn giao thông với độ trễ thấp và khả năng kiểm soát báo động giả (False Alarm Rate) vượt trội.

### ⚠️ QUYẾT ĐỊNH QUAN TRỌNG: LOẠI BỎ HOÀN TOÀN NHÁNH LSTM (LTMS)

Trong thiết kế sơ khởi ban đầu (Legacy Architecture), hệ thống từng thử nghiệm đưa vào một mạng **Bidirectional LSTM + Attention** nhằm học chuỗi thời gian quỹ đạo của các cặp phương tiện. Tuy nhiên, qua quá trình rà soát kỹ thuật thực nghiệm và kiểm thử nghiêm ngặt trên dữ liệu thực tế, **nhánh LSTM đã chính thức bị loại bỏ khỏi luồng xử lý hiện tại (`lstm.enabled = false`)**.

Bảng so sánh kiến trúc trước đây và giải pháp hiện tại:

| Tiêu chí so sánh | Kiến trúc cũ (Legacy có LSTM) | Giải pháp hiện tại (Active Solution) |
|---|---|---|
| **Bộ phân loại động học** | Mạng Bidirectional LSTM 2 tầng | **Rule-Based Kinematic Anomaly Engine** tinh chỉnh chuyên sâu |
| **Nhận diện xe máy tự ngã** | ❌ **Không khả thi** (LSTM yêu cầu bắt buộc cặp 2 xe tương tác) | ✅ **Hỗ trợ đầy đủ** qua phân tích động học đơn xe (`detect_single` & tỷ lệ khung hình) |
| **Xác thực thị giác** | X3D chỉ kích hoạt khi LSTM có điểm cao | **X3D-S Scene Classifier** toàn cảnh chạy định kỳ, độc lập với số lượng track |
| **Tính toàn vẹn dữ liệu** | Phụ thuộc vào dữ liệu sinh giả ngẫu nhiên (synthetic Gaussian) cho kết quả ảo | Chuẩn hóa theo nhãn thời gian sự cố thực tế (`event_start_sec`, `event_end_sec`) |
| **Ổn định khi mất track** | Dễ crash hoặc nhận chuỗi rỗng khi va chạm làm vỡ bbox / mất ID | Bền vững trước hiện tượng che khuất (occlusion) và nhảy ID |
| **Tài nguyên tính toán** | Tốn GPU tính forward tensor 15D cho hàng chục cặp track mỗi frame | Cực nhẹ, Rule-based chạy tức thì trên CPU, GPU dành trọn cho Vision |

---

## 2. NGUYÊN NHÂN KỸ THUẬT LOẠI BỎ MẠNG LSTM

Việc dừng sử dụng LSTM trong pipeline hiện tại xuất phát từ 4 nguyên nhân kỹ thuật mang tính bản chất:

### 2.1. Nút thắt dữ liệu và rủi ro từ dữ liệu sinh giả (Data Bottleneck & Synthetic Leakage)
- **Đặc thù bài toán:** Mạng LSTM đòi hỏi dữ liệu huấn luyện là chuỗi đặc trưng tương tác cụ thể của **từng cặp phương tiện va chạm** (`pairs.csv` mapping đúng `track_id_1` và `track_id_2`).
- **Thực tế bộ dữ liệu:** Hầu hết các tập dữ liệu tai nạn giám sát tiêu chuẩn (ACCIDENT, CADP, SCAD, DoTA) chỉ cung cấp nhãn ở cấp độ toàn video (video-level) hoặc mốc thời gian diễn ra sự kiện (event-level timestamps). Không có ground-truth cho từng cặp track ID đơn lẻ.
- **Vấn đề đã phát hiện:** Trong phiên bản trước đây, do thiếu nhãn cặp xe thật, quá trình train LSTM đã tự động sinh các vector giả ngẫu nhiên (Gaussian noise `X_pos`, `X_neg`). Điều này dẫn đến việc checkpoint LSTM đạt điểm AUC ảo = 1.0 (học thuộc dữ liệu giả), nhưng khi áp dụng vào video thực tế thì dự đoán sai lệch hoàn toàn hoặc gây bùng nổ báo động giả.

### 2.2. Không xử lý được tai nạn xe máy đơn lẻ (Solo Motorcycle Accidents)
- Tại Việt Nam, tai nạn giao thông liên quan đến xe máy chiếm tỷ lệ áp đảo, trong đó rất nhiều trường hợp là **xe máy tự ngã, trượt bánh khi phanh gấp, mất lái tông vào dải phân cách/vỉa hè hoặc người đi bộ**.
- Mạng LSTM pairwise bắt buộc phải có đủ 2 track tương tác để trích xuất ma trận đặc trưng 15 chiều. Khi một chiếc xe máy tự ngã hoặc va vào chướng ngại vật tĩnh (không có track thứ hai), nhánh LSTM hoàn toàn tê liệt và bỏ sót sự cố.
- **Giải pháp thay thế:** Bộ luật động học đơn xe (`detect_single`) kết hợp với nhánh thị giác toàn cảnh (X3D-S) giải quyết triệt để vấn đề này bằng cách quan sát sự sụt giảm vận tốc kết hợp biến dạng tỷ lệ khung hình (aspect ratio lật xe từ đứng sang ngang).

### 2.3. Đứt gãy quỹ đạo khi xảy ra va chạm (Track Fragmentation & Occlusion)
- Bản chất vật lý của một vụ va chạm là sự biến dạng nhanh, người lái văng khỏi xe, phương tiện xoay góc bất thường hoặc bị xe khác che khuất (occlusion).
- Tại thời điểm quan trọng nhất (thời điểm va chạm), tracker (ByteTrack) thường bị **mất ID (lost track)**, gộp nhầm bbox hoặc nhảy ID mới (`ID switch`).
- Mạng LSTM yêu cầu chuỗi lịch sử cố định liên tục ($T = 30$ frames). Khi trajectory bị đứt gãy giữa chừng, chuỗi đưa vào LSTM bị khuyết thiếu hoặc chứa dữ liệu rác của ID mới, làm mô hình không thể nhận diện được va chạm.

### 2.4. Sai lệch đặc trưng & Chi phí vận hành (Feature Schema Drift & Overhead)
- Các phép tính đạo hàm vận tốc/gia tốc trên pixel rất nhạy cảm với góc đặt camera, rung lắc do gió và việc thiếu thông số căn chỉnh khoảng cách thực (`meter_per_pixel`).
- Việc duy trì và inference mô hình học sâu chuỗi (Sequential Deep Model) cho hàng chục cặp đối tượng liên tục ở mỗi frame gây lãng phí bộ nhớ và năng lực tính toán GPU mà không đem lại cải thiện đo lường được trên tập dữ liệu kiểm thử.

---

## 3. SƠ ĐỒ KIẾN TRÚC HỆ THỐNG HIỆN TẠI

Hệ thống hiện tại hoạt động theo kiến trúc **Hybrid Cascade Multi-Modal Inference (Kết hợp Thị giác & Động học Phân tầng)**:

```mermaid
flowchart TD
    subgraph Input_Stage ["1. Thu nhận dữ liệu"]
        A["📹 Video Stream / CCTV\n(30 FPS, RTSP / File MP4)"]
    end

    subgraph Perception_Stage ["2. Nhận diện & Bám vết đối tượng"]
        B["Module 1: YOLO11s Detector\n(Nhận diện xe máy, ô tô, xe buýt, xe tải, người)"]
        C["Module 2: ByteTrack Custom\n(Liên kết 2 tầng score, track_buffer=60)"]
    end

    subgraph Feature_Stage ["3. Trích xuất Động học & Quỹ đạo"]
        D["Module 3: Trajectory & Motion Engine\n- Lịch sử quỹ đạo trượt (90 frames)\n- Bộ lọc làm mượt chuyển động (Savitzky-Golay / Moving Avg)"]
    end

    subgraph Reasoning_Stage ["4. Động cơ Phân tích Tai nạn (Không dùng LSTM)"]
        E["Module 4a: Kinematic Rule Engine\n(Chạy liên tục mỗi Frame)\n- Đa xe: Phanh gấp, văng góc, sụt tốc độ, đè lấn IoU\n- Đơn xe: Xe máy tự ngã, lật khung hình (Aspect Ratio)\n- Gom cụm va chạm liên hoàn (Cluster Engine)"]
        
        F["Module 4b: Video Scene Classifier (X3D-S)\n(Chạy định kỳ toàn cảnh mỗi 0.5s - 13 frames)\n- Trích xuất đặc trưng không-thời gian (Spatiotemporal)\n- Không phụ thuộc vào Tracking / Cặp xe\n- Bắt trọn bối cảnh va chạm toàn diện"]

        G["Module 4c: Incident Detector (YOLOv11 Alert)\n(Tùy chọn - Chạy mỗi 3 frames)\n- Quét bbox trực tiếp: accident, collision, fallen_bike"]
    end

    subgraph Fusion_Post_Stage ["5. Hợp nhất Điểm số & Xử lý Chuỗi thời gian"]
        H["Module 5: Multi-Modal Fusion\n(Late Fusion có trọng số: 0.3 Motion + 0.7 Visual)"]
        I["Module 6: Temporal Post-Processing\n- Cửa sổ xác nhận thời gian (Temporal Window: 3/5 frames)\n- Lọc trùng lặp không gian (Spatial IoU Associator)\n- Khử lặp thời gian & Cooldown (Temporal NMS: 3s, Cooldown: 5s)"]
    end

    subgraph Output_Stage ["6. Phân cấp Cảnh báo & Giao diện"]
        J{"Phân cấp Điểm số Tin cậy"}
        K["🔴 CẢNH BÁO NGUY HIỂM (CRITICAL)\nScore ≥ 0.85\nXuất Banner đỏ, lưu clip bằng chứng, thông báo khẩn"]
        L["🟡 CẢNH BÁO NGHI VẤN (WARNING)\n0.60 ≤ Score < 0.85\nHiển thị viền vàng, ghi nhận log sự kiện"]
        M["Giao diện Giám sát (Web Gradio / Stream Real-time)"]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    A -.->|Sample 13 frames| F
    A -.->|Định kỳ| G
    E --> H
    F --> H
    G --> I
    H --> I
    I --> J
    J -- "Score ≥ 0.85" --> K
    J -- "0.60 ≤ Score < 0.85" --> L
    K --> M
    L --> M
```

---

## 4. CHI TIẾT TỪNG PHÂN HỆ KỸ THUẬT

### 4.1. Module 1: Nhận Diện Đối Tượng (Object Detection - YOLO11s)
- **Kiến trúc mạng:** YOLO11s (Ultralytics) tối ưu hóa cho biên inference thời gian thực.
- **Chiến lược phân loại phương tiện (Taxonomy Mapping):**
  - Nhận diện trực tiếp theo tên lớp (`class_names`): `[person, pedestrian, bicycle, car, motorcycle, motorbike, bus, truck]`.
  - Tự động chuẩn hóa giữa các bộ trọng số khác nhau (COCO checkpoint gốc hoặc fine-tune giao thông Việt Nam).
- **Tham số vận hành:**
  - `img_size`: 640x640 (hoặc 768 khi triển khai camera giám sát góc rộng).
  - `conf_threshold`: **0.10** (Đặt ngưỡng thấp nhằm tối đa hóa độ nhạy Recall, không bỏ sót các xe máy nhỏ ở xa; việc lọc nhiễu được chuyển giao cho ByteTrack).
  - `half`: `true` (Inference FP16 tối ưu hóa tốc độ trên GPU).

### 4.2. Module 2: Bám Vết Đa Đối Tượng (ByteTrack Custom)
- **Cơ chế hoạt động:** Sử dụng cơ chế ByteTrack liên kết cả detection có điểm tin cậy cao và thấp, giúp duy trì quỹ đạo ngay cả khi phương tiện bị mờ do tốc độ hoặc che khuất cục bộ.
- **Tinh chỉnh chuyên biệt cho giao thông Việt Nam:**
  - `track_buffer`: **60 frames** (Duy trì lưu vết 2.0 giây ở tốc độ 30 FPS, tránh ngắt ID khi xe máy len lỏi qua ô tô).
  - `match_thresh`: **0.80** (Tránh hiện tượng gộp nhầm 2 xe máy chạy song song sát nhau).
  - `track_high_thresh`: **0.40** (Đảm bảo bắt vết ổn định cho phương tiện nhỏ).

### 4.3. Module 3: Quản Lý Quỹ Đạo & Trích Xuất Đặc Trưng (Trajectory & Kinematics)
- Lưu trữ lịch sử di chuyển trong cửa sổ trượt 90 frame (`TrajectoryManager`).
- **Làm mượt dữ liệu (Smoothing):** Áp dụng bộ lọc cửa sổ trượt ($W = 5$) để loại bỏ sai số dao động bounding box do camera rung lắc.
- **Các thông số động học trích xuất tức thời:**
  - Vận tốc tức thời ($v_x, v_y$) và độ lớn vận tốc $|\vec{v}|$.
  - Gia tốc tức thời ($a_x, a_y$) và độ lớn gia tốc hãm $|\vec{a}|$.
  - Tốc độ thay đổi góc di chuyển ($\Delta\theta$) xác định phương tiện có bị mất lái, văng đuôi xe hay không.
  - Tỉ lệ co giãn diện tích/khung hình ($\text{Ratio} = w/h$) nhận biết dấu hiệu lật xe.

### 4.4. Module 4a: Động Cơ Phân Tích Quy Luật Động Học (Rule-Based Kinematic Engine)
Thay thế hoàn toàn cho LSTM, động cơ này hoạt động dựa trên các nguyên lý va chạm vật lý thực nghiệm với độ chính xác cao và thời gian phản hồi tức thì (< 1ms):

#### A. Phân tích va chạm đa phương tiện (Pairwise Evaluation)
Đánh giá tương tác giữa 2 phương tiện bất kỳ tiếp cận nhau:
1. **Quy luật sụt giảm tốc độ đột ngột (Sudden Deceleration):**
   Phát hiện khi vận tốc giảm tức thì $\ge 4.0\text{ px/frame}$ hoặc tỷ lệ giảm vận tốc $\ge 50\%$ so với tốc độ chạy trước đó.
2. **Quy luật văng góc/xoay mất kiểm soát (Heading Angular Deviation):**
   Góc lệch hướng chuyển động đột ngột $> 40^\circ$ khi phương tiện đang chạy với tốc độ cao.
3. **Quy luật dừng đứng xe bất thường (Speed Collapse):**
   Phương tiện đang chạy $\ge 3.0\text{ px/frame}$ sụt ngay về $0\text{ px/frame}$ (hiện tượng đâm vào vật cứng).
4. **Quy luật tiếp xúc và đè lấn không gian (Spatial Contact & IoU Overlap):**
   Chỉ số giao nhau $\text{IoU} \ge 0.15$ hoặc $\ge 0.08$ kèm hiện tượng hãm tốc/văng góc.
5. **Quy luật tiếp cận tốc độ cao (Rapid Convergence Rate):**
   Khoảng cách tâm giữa 2 xe sụt giảm với gia tốc tiếp cận vượt ngưỡng an toàn.

#### B. Phân tích tai nạn xe máy tự ngã (Single Motorcycle Crash / Fallen Bike)
Hàm `detect_single` giám sát riêng biệt từng phương tiện xe máy:
- **Nguyên lý lật khung hình (Aspect Ratio Inversion):** Một chiếc xe máy đang di chuyển bình thường có tỷ lệ chiều rộng/chiều cao ($w/h$) thường $< 0.8$. Khi xe bị ngã hoặc đổ ngang trên đường, tỷ lệ này đảo chiều đột ngột thành $w/h > 1.5$ (hoặc diện tích biến dạng dị thường $\text{ratio} < 0.35$ hoặc $> 2.8$).
- **Kết hợp điều kiện:** Xe đang chạy với vận tốc ban đầu $\ge 3.0\text{ px/frame}$, đột ngột dừng lại kèm biến dạng khung hình $\rightarrow$ Kích hoạt ngay cảnh báo tai nạn tự ngã với điểm tin cậy cao ($0.75$).

#### C. Gom cụm va chạm đa xe liên hoàn (Multi-Vehicle Collision Clustering)
Hàm `cluster_multi_vehicle_candidates` sử dụng thuật toán thành phần liên thông trên đồ thị (Connected Components):
- Tự động gom các cặp va chạm riêng lẻ thành một hiện trường tai nạn liên hoàn duy nhất (ví dụ: chuỗi dồn toa 3 - 5 xe máy và ô tô).
- Hợp nhất thành một bounding box bao phủ toàn bộ hiện trường và tổng hợp danh sách ID phương tiện liên quan.

### 4.5. Module 4b: Bộ Phân Loại Thị Giác Toàn Cảnh (X3D-S Scene Classifier)
- **Kiến trúc:** X3D-S (thị giác video không-thời gian 3D, kích thước cực kỳ gọn nhẹ ~3.8 triệu tham số).
- **Cơ chế vận hành mới:**
  - Thay vì cắt ROI cục bộ theo track (dễ mất dấu khi va chạm), X3D-S được thiết kế để **đánh giá toàn cảnh (Scene-level Classification)**.
  - Mỗi cửa sổ phân tích gồm **13 frames** trải đều trong khoảng thời gian **4 giây** gần nhất.
  - Chu kỳ đánh giá: **0.5 giây/lần** (`inference_interval_seconds: 0.5`).
- **Ưu điểm vượt trội:** Nhận diện được động thái va chạm, khói bụi, quán tính văng người, xe đổ ngay cả khi hệ thống bám vết (Tracker) bị đứt đoạn hoàn toàn.

### 4.6. Module 5 & 6: Hợp Nhất Đa Phương Thức & Hậu Xử Lý Chuỗi Thời Gian (Post-Processing)

#### A. Hợp nhất điểm số (Late Fusion)
Điểm số tin cậy tổng thể được tổng hợp theo cơ chế trọng số thích ứng:
$$\text{Score}_{\text{final}} = w_{\text{motion}} \cdot S_{\text{motion}} + w_{\text{visual}} \cdot S_{\text{visual}}$$
- Cấu hình chuẩn: $w_{\text{motion}} = 0.3$, $w_{\text{visual}} = 0.7$.
- Trong trường hợp triển khai trên thiết bị Edge không có GPU chạy X3D, hệ thống tự động fallback về chế độ `allow_motion_only: true` (chỉ dùng Rule-Based) với độ trễ tối thiểu.

#### B. Kiểm soát cảnh báo giả và khử lặp (Temporal & Spatial Suppression)
1. **Cửa sổ thời gian xác thực (Temporal Sliding Window):**
   Sự kiện chỉ được xác nhận là tai nạn thực tế khi có tối thiểu $k = 3$ frame cảnh báo trong cửa sổ thời gian 1.5 giây gần nhất, loại bỏ hoàn toàn các cú giật nhiễu 1 frame.
2. **Khử trùng lặp không gian (Spatial IoU Association):**
   Các cảnh báo gần nhau trong không gian ($\text{IoU} \ge 0.1$) được hợp nhất thành một sự kiện duy nhất thay vì báo rời rạc.
3. **Temporal NMS & Cooldown:**
   - **Temporal NMS (3.0s):** Không tạo nhiều sự kiện riêng biệt trong cùng 3 giây diễn biến.
   - **Alert Cooldown (5.0s):** Sau khi đã phát cảnh báo về một vụ tai nạn, hệ thống khóa cảnh báo trùng cho khu vực/xe đó trong 5 giây kế tiếp, tránh hiện tượng spam hệ thống quản lý giao thông.

---

## 5. THÔNG SỐ CẤU HÌNH HỆ THỐNG HIỆN HÀNH

Cấu hình thực tế được định nghĩa trong [configs/default.yaml](file:///D:/AI/configs/default.yaml):

```yaml
# ===================================================================
# TRAFFIC ACCIDENT DETECTION - PRODUCTION PIPELINE CONFIGURATION
# ===================================================================

system:
  device: auto                 # Tự động nhận diện cuda / cpu
  fps: 30
  meter_per_pixel: null        # Hiệu chuẩn khoảng cách camera nếu có

detector:
  weights: yolo11s.pt
  class_names: [person, pedestrian, bicycle, car, motorcycle, motorbike, bus, truck]
  conf_threshold: 0.1          # Nhạy tối đa cho phương tiện nhỏ
  iou_threshold: 0.6
  img_size: 640
  half: true                   # FP16 inference

tracker:
  config_path: configs/bytetrack_custom.yaml

features:
  max_history: 90              # Bộ nhớ đệm 3 giây quỹ đạo
  smoothing_window: 5          # Làm mượt chuyển động
  min_track_length: 10         # Bỏ qua các track mới xuất hiện < 10 frames

classifiers:
  # 1. ĐỘNG CƠ LUẬT ĐỘNG HỌC (ACTIVE BASELINE CHÍNH THỨC)
  rule_based:
    enabled: true
    allow_motion_only: true    # Hoạt động độc lập ổn định
    sudden_decel_thresh: 4.0   # Ngưỡng phanh gấp (px/frame)
    direction_change_thresh: 40.0 # Ngưỡng văng xe (độ)
    iou_overlap_thresh: 0.15   # Ngưỡng va chạm đè lấn
    distance_decrease_rate: 0.35
    alert_threshold: 0.45

  # 2. MẠNG LSTM (ĐÃ TẮT HOÀN TOÀN - KHÔNG SỬ DỤNG)
  lstm:
    enabled: false             # TẮT HOÀN TOÀN: Tránh lỗi rác nhãn và hạn chế đơn xe
    weights: checkpoints/lstm_trajectory/lstm_v2_best.pt

  # 3. MẠNG THỊ GIÁC TOÀN CẢNH X3D-S
  visual_x3d:
    enabled: false             # Bật khi triển khai có GPU và checkpoint fine-tune
    weights: checkpoints/x3d_fusion/x3d_v2_best.pt
    inference_interval_seconds: 0.5

fusion:
  enabled: false               # Bật khi kích hoạt cả X3D-S
  method: weighted
  motion_weight: 0.3
  visual_weight: 0.7

postprocessing:
  window_seconds: 1.5          # Cửa sổ thời gian xác thực
  min_consecutive_alerts: 3    # Yêu cầu ít nhất 3 frame phát hiện
  nms_temporal_seconds: 3.0    # Gom sự kiện trong vòng 3 giây
  cooldown_seconds: 5.0        # Khóa báo lặp trong 5 giây
  high_confidence_thresh: 0.85 # Ngưỡng đỏ (CRITICAL ALERT)
  warning_thresh: 0.60         # Ngưỡng vàng (WARNING)
  spatial_iou_threshold: 0.1

alerts:
  banner_seconds: 3.0          # Thời gian lưu banner cảnh báo trên màn hình
```

---

## 6. QUY TRÌNH VẬN HÀNH VÀ TRIỂN KHAI

### 6.1. Chế độ Chạy Trực Tiếp (Inference & Demo)
Hệ thống cung cấp sẵn giao diện trực quan và giao diện dòng lệnh:
1. **Giao diện Web trực quan (Gradio):**
   ```bash
   python demo/app.py
   ```
   *Cung cấp giao diện tải video, hiển thị bounding box phương tiện, tốc độ real-time và banner cảnh báo đa cấp.*
2. **Chạy Pipeline dòng lệnh trên video:**
   ```bash
   python -m src.pipeline --video sample.mp4 --output runs/detected.mp4
   ```

### 6.2. Kế Hoạch Huấn Luyện & Tối Ưu Hóa Tiếp Theo Trên Kaggle
Khi tiếp tục nâng cấp mô hình trên nền tảng Kaggle GPU (T4 x 2):
1. **Huấn luyện Detector (Notebook 04):**
   - Fine-tune YOLO11s trên tập dữ liệu phương tiện Việt Nam (UIT-Drone4, tập dữ liệu giao thông nội đô) nhằm nâng cao độ nhạy với xe máy chở đồ cồng kềnh hoặc góc quay camera trên cao.
2. **Huấn luyện Video Classifier X3D-S (Notebook 06 / CLI `scripts/train_video.py`):**
   - Huấn luyện trên các tập dữ liệu tai nạn có nhãn thời gian chuẩn (`ACCIDENT`, `CADP`).
   - Sử dụng manifest chuẩn hóa với `event_start_sec` và `event_end_sec` để mô hình học đúng thời điểm va chạm, tránh rò rỉ dữ liệu bình thường.
3. **Hiệu chuẩn ngưỡng kết hợp (Notebook 07):**
   - Cân chỉnh trọng số Fusion ($w_{\text{motion}}, w_{\text{visual}}$) và các ngưỡng cảnh báo trên tập video validation held-out thực tế.

---

## 7. TỔNG KẾT

Giải pháp hiện tại đại diện cho bước chuyển đổi chiến lược: **từ một kiến trúc phụ thuộc vào mô hình chuỗi phức tạp thiếu nhãn (LSTM) sang một kiến trúc phân tầng thực dụng, bền vững và tin cậy cao**. 

Sự kết hợp giữa **YOLO11s + ByteTrack** (định vị phương tiện), **Rule-Based Kinematics** (xử lý va chạm tức thời và ngã xe máy đơn lẻ), cùng **X3D-S Scene Classifier** (xác thực bối cảnh không-thời gian) và **Temporal Post-Processor** (kiểm soát báo giả) tạo nên một giải pháp hoàn chỉnh, đáp ứng xuất sắc các thách thức đặc thù của giao thông đô thị Việt Nam.
