# Hướng dẫn Kaggle từng bước — dataset có sẵn và notebook đã cấu hình

Cập nhật 08/11/2026. Bản này ưu tiên **Add Input dataset có sẵn trên Kaggle**, không yêu cầu tải video về máy rồi upload lại. Bạn chỉ cần upload mã nguồn và import các notebook mới. Đã bổ sung cách resume X3D từ `checkp-x3ds/last.pt` và xử lý lỗi `The source state dict is empty`.

Đã kiểm tra danh sách file, metadata, bảng lớp và một số video/nhãn mẫu qua API công khai Kaggle. Các bộ chuyển đổi được kiểm thử local. **Chưa huấn luyện đầy đủ trên Kaggle, chưa có kết quả accuracy mới.**

Thông tin dataset bên dưới là kết quả kiểm tra của bản hướng dẫn 06/11; lần sửa này đối chiếu với mã nguồn/notebook local, không xác minh lại toàn bộ dataset. Bản sửa scaler đã chạy qua 9 kiểm thử local trên CPU, chưa kiểm chứng CUDA trên Kaggle.

## Bắt đầu từ đâu?

| Tình trạng của bạn | Thực hiện |
|---|---|
| Đang gặp lỗi resume X3D như traceback đã gửi | Đến **mục 9**, làm lần lượt 9.1–9.7; không cần train lại từ đầu |
| Chưa chạy lần nào | Mục 3 → 4 → 5 → 7 → 8 → 10 → 11 |
| Muốn fine-tune detector phương tiện trước X3D | Thêm mục 6 sau mục 5 |
| Train X3D xong, đã lưu `best.pt` và `visual_pipeline.yaml` | Mục 8.3 → 10 → 11 |

**Quy ước thao tác:** một khối `python` là một cell Code trên Kaggle; khối `powershell` chỉ chạy tại Windows. Chèn cell bằng nút **+ Code**, chạy bằng **Shift + Enter**, chờ cell hết trạng thái chạy rồi mới chuyển bước. Các nhánh “train mới”, “smoke” và “resume” là lựa chọn thay thế trong cùng cell train; không để cả ba chạy khi bấm Run All.

Các đoạn có đường dẫn mẫu phải thay bằng đường dẫn trong cây Input của phiên hiện tại. Riêng mục 9 dùng đường dẫn checkpoint bạn đã cung cấp, nhưng vẫn kiểm tra file tồn tại trước khi nạp.

## 1. Dataset đã chọn

| Dataset — bấm link để mở | Notebook sử dụng | Nội dung đã xác minh | Giới hạn |
|---|---|---|---|
| [picekl/accident](https://www.kaggle.com/datasets/picekl/accident) | 00, 06, 07, 08, 09 | metadata-real.csv; real_videos/*.mp4; thời điểm và bbox va chạm; split train/test | Phần real gồm clip tai nạn, không có nhóm normal riêng |
| [mexwell/motorcycle-accident-video-dataset](https://www.kaggle.com/datasets/mexwell/motorcycle-accident-video-dataset) | 00, 06, 07, 08 | train.csv; train/train/*.mp4; 68 driving và 68 accident | Mặc định chỉ dùng driving làm mẫu âm; accident chưa có nhãn thời điểm |
| [nadinpethiyagoda/vehicle-dataset-for-yolo](https://www.kaggle.com/datasets/nadinpethiyagoda/vehicle-dataset-for-yolo) | 04, tùy chọn | vehicle dataset/classes.txt; ảnh và bbox train/validation; sáu lớp xe | Không có official test hoặc recording IDs |

Thông tin cấu trúc được đối chiếu từ metadata/files tải trực tiếp ở các trang dataset trên. Mount trong notebook có thể có thêm tầng thư mục; adapter tự tìm file đặc trưng.

**Baseline mặc định:** ACCIDENT cung cấp video tai nạn CCTV có thời điểm; bộ motorcycle cung cấp video driving theo nhãn tác giả. Hai nguồn khác góc quay và mất cân bằng số mẫu. Mô hình có thể học phân biệt CCTV/dashcam thay vì tai nạn. Cần bổ sung normal CCTV cùng miền và test camera đích trước khi kết luận chất lượng triển khai.

Không dùng các nguồn sau một cách thay thế tùy ý:

- [CCD của asefjamilajwad](https://www.kaggle.com/datasets/asefjamilajwad/car-crash-dataset-ccd) chứa các frame JPG trích xuất, không khớp adapter video MP4 hiện tại.
- [ACCIDENT competition](https://www.kaggle.com/competitions/accident) khác Dataset picekl/accident. Chọn đúng Dataset, không lấy competition test làm train.
- Video accident của bộ motorcycle chưa được dùng tự động: CSV chỉ có filename/case/duration, chưa biết tai nạn xảy ra lúc nào. Muốn bổ sung phải gán thời điểm thật; không lấy giữa video làm nhãn giả.
- Bộ ảnh xe sáu lớp chỉ phục vụ detector phương tiện, không phải nhãn tai nạn.

## 2. Lộ trình và Input của từng notebook

**Lần đầu:** 00 → 06 → 07 → 08, dùng YOLO11s pretrained để tìm phương tiện.

**Có fine-tune detector:** 00 → 04 → 06 → 07 → 08.

| Notebook | Dataset cần Add Input | Output/checkpoint cần Add Input |
|---|---|---|
| 00_template_colab_kaggle | ACCIDENT + Motorcycle | Không |
| 04_yolo_finetune | Vehicle Dataset for YOLO | Không |
| 06_x3d_finetune | ACCIDENT + Motorcycle | Output 04 nếu đã train detector |
| 07_fusion_training | ACCIDENT + Motorcycle | Output 06, output 04 nếu cấu hình dùng detector mới |
| 08_demo | ACCIDENT + Motorcycle | Output 07 + output 06 + output 04 nếu có |
| 09_yolo_accident_finetune, tùy chọn | ACCIDENT | Không |
| 05_lstm_training, tùy chọn | ACCIDENT + Motorcycle + pairs.csv đã gán nhãn | Detector tương ứng nếu dùng |

Mọi notebook đều cần **dataset mã nguồn**. Notebook 01–03 cũ không thuộc lộ trình đã cấu hình này. Không cần chạy mọi số từ 00 đến 09.

## 3. Chuẩn bị mã nguồn tại Windows

1. Mở File Explorer tại D:\AI.
2. Nhấn thanh địa chỉ, nhập powershell, nhấn Enter.
3. Chạy:

```powershell
Set-Location D:\AI
.\venv\Scripts\python.exe scripts/package_kaggle.py
```

Nếu máy bạn không dùng môi trường `D:\AI\venv`, thay `.\venv\Scripts\python.exe` bằng `python` của môi trường dự án.

4. Mở D:\AI\results\traffic-accident-kaggle-code.zip.
5. Nhấp phải → Extract All… → giải nén vào thư mục mới.
6. Kiểm tra có src, scripts, configs, notebooks, setup.py, requirements-kaggle.txt.
7. Kiểm tra riêng scripts/kaggle_datasets.py. Thiếu file này nghĩa là đang dùng gói cũ.

Notebook để import nằm trong D:\AI\notebooks hoặc gói ZIP mới. Dùng **code mới cùng notebook mới**. Nếu đã upload code, tạo version mới cho dataset code và chọn đúng version trong Input.

**Sau bản sửa resume ngày 08/11:** phải chạy lệnh đóng gói ở trên lại. ZIP tạo trước bản sửa vẫn chứa dòng nạp scaler gây lỗi. File `src/training/train.py` trong gói mới cần có hàm `_restore_scaler` và lời gọi `_restore_scaler(scaler, state.get("scaler"))`.

Không cần tự sinh lại notebook. Nếu sau này sửa script sinh notebook, chạy python scripts/build_kaggle_notebooks.py; script này đã lưu cả cấu hình dataset nên sinh lại không mất cấu hình.

## 4. Tạo notebook và gắn dữ liệu có sẵn

### 4.1. Upload mã nguồn một lần

1. Đăng nhập [Kaggle](https://www.kaggle.com/).
2. Chọn Datasets → New Dataset, hoặc Create → New Dataset.
3. Đặt tên traffic-accident-code, chọn Private nếu dùng cá nhân.
4. Upload nội dung thư mục code đã giải nén, giữ nguyên cây thư mục.
5. Nhấn Create, chờ xử lý xong.
6. Mở Data Explorer; phải thấy src/pipeline.py và scripts/kaggle_datasets.py.

Nếu chỉ thấy một ZIP, upload lại nội dung giải nén. Setup tự tìm thư mục mã nguồn, không tự giải nén ZIP tùy ý.

**Cập nhật dataset code đã có:** mở dataset code của bạn → chọn **New Version** hoặc chức năng cập nhật tương ứng → upload cây file của gói vừa tạo → lưu version. Trong notebook, chọn version mới của Input code; nếu giao diện không cho đổi trực tiếp, gỡ Input code cũ rồi thêm lại bản mới. Không gỡ dataset video/checkpoint. Ghi lại số version code trong mô tả lần chạy.

### 4.2. Import notebook 00

1. Mở [Kaggle Code](https://www.kaggle.com/code) → New Notebook.
2. Đổi tên thành accident-00-setup.
3. Chọn File → Import Notebook hoặc Upload Notebook tùy giao diện.
4. Chọn D:\AI\notebooks\00_template_colab_kaggle.ipynb.
5. Xác nhận import, chờ nội dung notebook hiện ra.

### 4.3. Add Input dataset, không tải video về máy

1. Mở panel Input bên phải → Add Input, một số giao diện gọi Add Data.
2. Tìm dataset code của bạn → nhấn thêm.
3. Tìm picekl/accident → đối chiếu tác giả picekl → nhấn thêm.
4. Tìm mexwell/motorcycle-accident-video-dataset → đối chiếu tác giả mexwell → nhấn thêm.
5. Nếu tìm bằng slug không ra, mở link mục 1, tìm theo tên dataset và đối chiếu tác giả.
6. Mở cây Input; kiểm tra có metadata-real.csv và train.csv của motorcycle.

Không cần tải video, nén rồi upload lại. Không cần API key để đọc các file đã gắn bằng Add Input. Nếu Kaggle hiện điều kiện truy cập/sử dụng, làm theo thông báo trên trang.

Bản đã kiểm tra: ACCIDENT version 9, Motorcycle version 1, Vehicle version 1. Ghi version thực tế vào ghi chú lần chạy. Nếu version mới đổi schema, adapter sẽ báo lỗi thay vì đoán nhãn.

### 4.4. Bật GPU và Internet

1. Mở Settings hoặc Session options.
2. Accelerator → GPU, chọn loại có sẵn trong tài khoản.
3. Bật Internet để cài thư viện và tải pretrained weights.
4. Nếu có yêu cầu xác minh tài khoản, hoàn thành theo Kaggle.
5. Restart phiên sau đổi phần cứng nếu được yêu cầu.

Mã mặc định dùng GPU 0; hai T4 không tự gộp VRAM. Hạn mức xem trực tiếp trên tài khoản. Không dùng TPU cho quy trình này.

### 4.5. Chạy cell setup

1. Bấm ô code → Shift + Enter. Chờ cell xong trước khi chạy tiếp.
2. Giữ CODE_DIR=None và INSTALL_DEPS=True.
3. Setup tìm src/pipeline.py, copy code vào working và cài package.
4. Kiểm tra CUDA: True, tên GPU và working directory.
5. Nếu có nhiều bản code trong Input, gỡ bản cũ hoặc điền CODE_DIR cụ thể.

```text
WORK_DIR = /kaggle/working/accident_project
OUT      = /kaggle/working/accident_project/outputs
```

Input dùng để đọc, working dùng để ghi. Giữ torch/torchvision CUDA của Kaggle, không thay bằng wheel CPU. Cơ chế Input, GPU và output/version được đối chiếu với [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks); vị trí nút có thể thay đổi.

### 4.6. Kiểm tra đang dùng đúng code mới

Sau setup, thêm một cell:

```python
from pathlib import Path
import importlib
import inspect
import torch
import src.training.train as training

importlib.reload(training)
train_model = training.train_model
print('Code đang dùng:', training.__file__)
print('Có bản sửa scaler:', hasattr(training, '_restore_scaler'))
print('CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Chọn GPU rồi chạy lại setup trước khi train X3D.'
```

Kết quả mong đợi: code ở `/kaggle/working/accident_project/src/training/train.py`, bản sửa scaler `True`, CUDA `True`. `False` ở scaler nghĩa là chưa dùng bản sửa chuẩn; cập nhật code hoặc áp dụng mục 9.3.

Nếu setup báo có nhiều `CODE_DIR`, hoặc vừa cập nhật Input nhưng code working vẫn cũ:

1. Chạy cell sau để liệt kê **thư mục gốc của code trong Input**:

   ```python
   from pathlib import Path
   for p in Path('/kaggle/input').rglob('src/pipeline.py'):
       print(p.parent.parent)
   ```

2. Trong **cell setup có sẵn**, thay dòng `CODE_DIR = None` bằng `CODE_DIR = Path('đường dẫn code mới vừa in')`. Không chỉ gán ở cell trước, vì setup sẽ gán lại biến này.
3. Chạy lại cell setup để copy code từ Input vào working. Không chạy setup trong khi cell train còn hoạt động.
4. Chạy lại cell kiểm tra phía trên. `importlib.reload` và gán lại `train_model` giúp phiên hiện tại dùng hàm mới; chỉ sửa file trên đĩa chưa cập nhật hàm đã import.

Nếu cập nhật nhiều module hoặc thay thư viện, lưu output cần giữ rồi restart kernel và chạy lại từ setup. Việc cập nhật Input không tự cập nhật các module đã nạp trong bộ nhớ.

## 5. Notebook 00: tự tạo manifest và audit

Sau setup, chạy cell Chuẩn bị manifest và kiểm tra dữ liệu. Không cần điền YOUR_DATASET:

```python
from scripts.kaggle_datasets import prepare_accident_video
MANIFEST, EVENT_MANIFEST = prepare_accident_video(OUT / 'prepared_data')
DATA_ROOT = MANIFEST.parent
```

Adapter tìm metadata-real.csv và nhận diện CSV motorcycle theo filename/case/duration. Nếu có nhiều bản phù hợp, nó dừng yêu cầu chọn root cụ thể.

Kết quả:

```text
outputs/
  prepared_data/
    video_manifest.csv
    event_manifest.json
    dataset_report.json
  data_audit.json
  environment.txt
```

### 5.1. Cách sử dụng nhãn

- ACCIDENT real: label=1, dùng accident_time sẵn có. Thời lượng được đọc từ decoder thực tế.
- Nhãn gốc là một thời điểm. Adapter biểu diễn bằng khoảng một frame từ accident_time, chặn tại cuối video để khớp schema. **Không phải nhãn thời lượng toàn bộ sự cố**, không dùng để báo metric độ dài sự cố.
- Motorcycle: chỉ case=driving là label=0. Các hàng accident bị bỏ qua vì chưa có thời điểm.
- vehicle_type=unknown: không tự suy loại xe tham gia tai nạn từ tên dataset hoặc loại collision.

### 5.2. Cách chia split

1. Giữ official test ACCIDENT riêng, dùng split_in_distribution.
2. Các clip source_00, source_01 được gom theo prefix nguồn.
3. Nhóm nguồn có mặt trong cả train/test bị loại khỏi cả hai. Metadata kiểm tra có ba nhóm như vậy; xem danh sách trong report. Không chuyển test vào train.
4. Pool train còn lại được chia theo nguồn: khoảng 70% train, 15% val chọn checkpoint, phần còn lại calibration.
5. Driving chia khoảng 60% train, 15% val, 10% calibration, phần còn lại test; số thực tế phụ thuộc làm tròn, xem report.
6. Seed 42, nguồn không xuất hiện ở nhiều split.
7. Trong event_manifest.json, calibration được ghi split=val vì API hiệu chuẩn dùng tên đó. Nó độc lập với val trong CSV chọn checkpoint.

Đây là split phục vụ dự án, không phải benchmark nguyên gốc: đã loại nguồn xung đột và thêm negative khác miền. Suy nguồn theo tên không phát hiện hết reupload/crop; cần rà soát bổ sung trước báo cáo chính thức.

### 5.3. Điều kiện chạy tiếp

1. Không có traceback; bảng đếm có cả 0 và 1 ở train/val/calibration/test.
2. Đọc dataset_report.json để biết seed, hash metadata, nguồn bị loại và cảnh báo.
3. Audit phải đọc các khoảng video nên có thể lâu; không chỉ đọc CSV.
4. Mặc định hash_files=False. Muốn kiểm tra trùng byte toàn bộ video, đổi thành True; thao tác đọc hàng chục GB có thể tốn thời gian.

Cảnh báo thiếu loại xe là dự kiến với profile này, giới hạn việc báo recall xe máy chứ không phải lỗi import.

### 5.4. Mở kết quả để kiểm tra trước khi train

Chạy cell sau sau cell manifest/audit:

```python
import json
import pandas as pd

frame = pd.read_csv(MANIFEST)
print('Manifest:', MANIFEST)
print(pd.crosstab(frame['split'], frame['label']))
display(frame.head())
print((OUT / 'prepared_data' / 'dataset_report.json').read_text())
assert (OUT / 'data_audit.json').is_file()
assert set(frame.loc[frame['split'] == 'train', 'label']) == {0, 1}
assert set(frame.loc[frame['split'] == 'val', 'label']) == {0, 1}
```

Nếu có traceback ở bước audit, xử lý trước khi chuyển sang train. Notebook 00 chỉ chuẩn bị/kiểm tra dữ liệu; nó không tạo checkpoint X3D. Notebook 06 sẽ chạy lại cell chuẩn bị dữ liệu trong phiên riêng.

## 6. Notebook 04: fine-tune YOLO phương tiện, tùy chọn

1. Tạo accident-04-vehicles, import 04_yolo_finetune.ipynb mới.
2. Add Input code và nadinpethiyagoda/vehicle-dataset-for-yolo.
3. Bật GPU/Internet, chạy setup.
4. Chạy cell dataset. Adapter tự tìm classes.txt, tạo YAML và liên kết ảnh/nhãn vào working.
5. Chạy audit, đọc số ảnh/bbox từng lớp.
6. Lần thử: EPOCHS=1, RUN_NAME='vehicles_smoke', RESUME=None.
7. Sau thử thành công: sửa chính cell train thành EPOCHS=80, RUN_NAME='vehicles_yolo11s', RESUME=None; ảnh 768, batch 8 là điểm xuất phát.
8. OOM: run mới, batch 4 hoặc 2 và tên run khác.
9. Chạy validation, xuất vehicles_pipeline.yaml, lưu output theo mục 8.

Giữ ID gốc: 0 car, 1 threewheel, 2 bus, 3 truck, 4 motorbike, 5 van. YAML runtime xuất đúng class_names, gồm cả van/threewheel; không dùng ID COCO cho checkpoint này.

Dataset không có recording IDs. groups.csv sinh bằng hash ảnh để bắt trùng byte, **không chứng minh độc lập recording**. Adapter giữ split tác giả nhưng loại ảnh valid trùng byte với train khỏi bản chuẩn bị trong `/kaggle/working`; số lượng và đường dẫn được ghi trong `prepared_vehicles/dataset_report.json`. Audit vẫn dừng nếu còn trùng giữa split. Dataset không có official test nên giữ RUN_FINAL_TEST=False; bật True sẽ báo cần test riêng.

Để resume YOLO: gắn last.pt của chính run 04, chạy lại setup và cell chuẩn hóa dữ liệu để tái tạo YAML, rồi đặt RESUME về đường dẫn checkpoint và chạy nhánh resume=True có sẵn. Giữ cùng dataset/version. best.pt dùng suy luận; dùng last.pt để khôi phục optimizer và trạng thái train.

## 7. Notebook 06: huấn luyện X3D

### 7.1. Khởi tạo

1. Tạo accident-06-x3d, import 06_x3d_finetune.ipynb mới.
2. Add Input code, ACCIDENT và Motorcycle.
3. Nếu đã train 04, Add Input output 04 có weights và vehicles_pipeline.yaml.
4. Bật GPU/Internet, chạy setup rồi cell Manifest.
5. Manifest/split được tạo lại nhất quán; không cần gắn output 00.

Trong notebook 06 hiện tại, chạy theo **nội dung cell**, không dựa vào số thực thi `[1]`, `[2]`:

| Thứ tự | Cell cần chạy | Kết quả cần thấy |
|---|---|---|
| 1 | Cell setup dài, bắt đầu bằng `from pathlib import Path` | Working directory đúng, CUDA True |
| 2 | Cell kiểm tra code ở mục 4.6 | Đã nạp bản sửa scaler |
| 3 | Cell dưới tiêu đề `1. Manifest Kaggle tự động` | Report audit, có `MANIFEST`, `DATA_ROOT` |
| 4 | Cell train dưới tiêu đề `2. Train` | Chọn một cấu hình: mục 7.2, 7.3 hoặc 9.6 |
| 5 | Cell cuối bắt đầu bằng `import yaml` | Xuất `visual_pipeline.yaml` |
| 6 | Cell lưu kết quả tại mục 8.2 | ZIP để tải/lưu ngoài phiên |

Nếu đã có `last.pt` của run cần tiếp tục, bỏ qua smoke và train mới, làm mục 9 sau bước manifest/audit.

### 7.2. Thử một epoch

Tạm thay lời gọi train trong cell bằng:

```python
from src.training.train import train_model
BEST = train_model(
    'video', MANIFEST, OUT / 'x3d_smoke', data_root=DATA_ROOT,
    epochs=1, batch_size=2, accumulation=8, workers=2, patience=5,
    num_frames=13, crop_size=182, clip_seconds=4.0,
    resume=None, max_hours=1,
)
print(BEST)
```

Một epoch vẫn duyệt toàn bộ train/val. max_hours kiểm tra cuối epoch, không ngắt giữa epoch. Kiểm tra x3d_smoke/best.pt, last.pt, history.json. Đây là kiểm tra quy trình, chưa phải kết luận accuracy.

### 7.3. Train đầy đủ

Thay chính cell đó bằng cấu hình notebook mới:

```python
from src.training.train import train_model
RESUME = None
BEST = train_model(
    'video', MANIFEST, OUT / 'x3d_kaggle_v1', data_root=DATA_ROOT,
    epochs=20, batch_size=4, accumulation=4, workers=2, patience=5,
    num_frames=13, crop_size=182, clip_seconds=4.0,
    resume=RESUME, max_hours=9,
)
print('Best:', BEST)
```

Không resume smoke 1 epoch thành run 20 epoch. OOM thì bắt đầu run mới batch2/accum8, giữ các giá trị đó khi resume. Chỉ giữ một cell train hoạt động; Save & Run All sẽ chạy tất cả cell.

**Trong lúc train:** vòng lặp hiện tại chỉ in một dòng JSON sau mỗi epoch, không có progress bar từng batch. Có thể chờ lâu trước dòng đầu tiên; xem mức dùng GPU/CPU và Logs của phiên để theo dõi. Ví dụ cấu trúc log:

```text
{"epoch": 0, "train_loss": ..., "val_ap": ..., "val_roc_auc": ...}
```

`epoch=0` là epoch thứ nhất. `val_ap` được dùng để chọn `best.pt`; `last.pt` được lưu sau mỗi epoch hoàn tất. Không nhấn chạy cell train lần nữa khi cell đang chạy. Nếu dừng giữa epoch, lần resume quay về cuối epoch đã lưu gần nhất; các batch đang chạy dở chưa được lưu.

`max_hours=9` là mốc kiểm tra **cuối epoch**, không bảo đảm phiên kết thúc đúng sau 9 giờ. Chọn thấp hơn thời gian còn lại của phiên để chừa thời gian lưu. `patience=5` có thể kết thúc sớm trước 20 epoch nếu validation AP không cải thiện.

### 7.4. Xuất cấu hình

Chạy cell cuối. Có đúng một vehicles_pipeline.yaml trong Input thì notebook đọc và sửa đường dẫn YOLO tự động; không có thì dùng YOLO11s pretrained. Sau đó bật X3D, xuất visual_pipeline.yaml.

allow_motion_only=False tắt cảnh báo chỉ dựa motion; không bảo đảm mọi cảnh báo còn lại đều đúng.

Sau cell xuất cấu hình, kiểm tra:

```python
print('Checkpoint tốt nhất:', BEST)
assert Path(BEST).is_file()
assert (OUT / 'visual_pipeline.yaml').is_file()
for p in sorted(Path(BEST).parent.iterdir()):
    if p.is_file():
        print(p.name, round(p.stat().st_size / 2**20, 2), 'MiB')
```

Run mới thường có `best.pt`, `last.pt`, `history.json`, `val_predictions.npz`. Nếu resume không cải thiện AP, thư mục mới có thể thiếu `val_predictions.npz`; file dự đoán ứng với best cũ cần lấy từ output cũ. Nếu checkpoint đã đủ tổng epoch thì không có epoch mới chạy, nên cũng không có `last.pt` mới. Luôn giữ output cũ cùng output resume.

## 8. Lưu output và chuyển notebook

### 8.1. Save Version

1. Kiểm tra Input và cấu hình các cell.
2. Save Version → Save & Run All.
3. Ghi mô tả như ACCIDENT-v9 + driving-v1, x3d20, batch4-accum4.
4. Xác nhận, theo dõi Logs và đợi hoàn tất.
5. Mở Output, xác nhận checkpoint/YAML tồn tại.

Save & Run All chạy từ đầu trong phiên riêng; không tiếp tục bộ nhớ phiên tương tác. Nếu train tương tác đã xong mà vẫn RESUME=None, sẽ train lại. Muốn giữ ngay kết quả tương tác, tải file/ZIP xuống; chỉ dùng tùy chọn lưu output hiện tại nếu giao diện cung cấp, rồi kiểm tra version đã lưu. [Cơ chế output của Kaggle](https://www.kaggle.com/docs/notebooks).

Chọn cách chạy trước khi bắt đầu:

- **Chạy tương tác:** chạy từng cell, train xong thì xuất YAML và tải ZIP ngay. Nếu sau đó chọn Save & Run All, coi đó là một lần chạy mới và kiểm tra lại cell train.
- **Chạy nền bằng Save & Run All:** sau khi kiểm tra setup/dữ liệu và chỉnh các cell, lưu version chạy tất cả. Theo dõi Logs của version đó; khi hoàn tất, mở đúng version → Output để lấy file. `last.pt` dùng cho resume phải được gắn bằng Input, không chỉ tồn tại trong working của phiên tương tác trước.

Không tắt phiên tương tác trước khi đã tải hoặc xác nhận output được lưu trong version. Khi đổi GPU/restart session, nên coi dữ liệu working chưa lưu là có nguy cơ mất.

### 8.2. ZIP để tải về

Với X3D, thêm cell cuối **sau khi train và xuất YAML xong**. Cell này chỉ nén checkpoint, manifest, cấu hình và report cần giữ:

```python
from pathlib import Path
import zipfile

run_dir = Path(BEST).parent
files = list(run_dir.glob('*'))
files += list((OUT / 'prepared_data').glob('*'))
files += [OUT / name for name in (
    'visual_pipeline.yaml', 'vehicles_pipeline.yaml',
    'environment.txt', 'data_audit.json',
)]
archive = Path('/kaggle/working/x3d_resume_bundle.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):
        if p.is_file():
            z.write(p, p.relative_to(OUT).as_posix())
print(archive)
print('Dung lượng MiB:', round(archive.stat().st_size / 2**20, 2))
```

1. Mở danh sách file Output của phiên, tìm `x3d_resume_bundle.zip`; làm mới danh sách nếu cần.
2. Chọn Download, đợi tải xong; mở ZIP trên Windows để kiểm tra có `x3d_kaggle_v1/last.pt`, `best.pt`, `prepared_data/video_manifest.csv` và `visual_pipeline.yaml` (tên thư mục run có thể khác).
3. Khi cần tạo Dataset checkpoint, giải nén và upload **giữ nguyên thư mục run**. `restore_config` ở 07/08 dùng tên thư mục run để tìm lại weights; chỉ upload `best.pt` ở gốc có thể khiến cấu hình tự động không tìm được.
4. Nếu muốn resume ngay phiên sau, kiểm tra riêng `last.pt` đã tải được. Nếu resume không chạy epoch mới, lấy `last.pt` từ output cũ.

Nếu train lỗi trước khi biến `BEST` được gán nhưng đã có epoch hoàn tất, thay `run_dir = Path(BEST).parent` bằng đường dẫn run đang dùng, chẳng hạn `run_dir = OUT / 'x3d_kaggle_v1'`, rồi đóng gói checkpoint hiện có. YAML có thể chưa được tạo; bước đó thực hiện sau khi resume thành công.

Với 04, tải thư mục `yolo`, YAML, audit, environment; tránh nén toàn bộ OUT vì thư mục ảnh chuẩn bị có symlink, công cụ nén có thể đưa cả dataset ảnh vào ZIP. Với 07/08, tải thêm các JSON, YAML và video kết quả của notebook tương ứng.

Giữ best.pt, last.pt, history.json, val_predictions.npz, environment.txt, YAML, data_audit.json và prepared_data. YOLO giữ thêm results.csv, args.yaml và audit dataset.

### 8.3. Add Input output trước

1. Notebook mới → Add Input → tìm notebook trước đã hoàn tất.
2. Chọn đúng version có output → thêm vào.
3. Mở cây Input, kiểm tra YAML và thư mục weights thật.
4. Không tìm được output thì tải ZIP, upload nội dung thành Dataset checkpoint.

Notebook tự chuyển đường dẫn weights bằng tên thư mục run. Nếu có hai output cùng tên run, nó dừng để tránh chọn nhầm. Chỉ gắn version muốn dùng hoặc sửa YAML rõ ràng.

Output 07 không tự chứa weights vốn nằm trong Input của nó; 08 vẫn cần output 06/04 gốc.

## 9. Resume X3D

Đây là quy trình dành cho checkpoint bạn đang dùng: `/kaggle/input/datasets/thanhnd2005/checkp-x3ds/last.pt`. Làm lần lượt các bước dưới đây. Không đổi `RESUME=None` để chữa lỗi scaler vì việc đó sẽ bắt đầu train mới.

### 9.1. Gắn đủ Input và chạy setup

1. Mở notebook 06 đang dùng, hoặc import lại `06_x3d_finetune.ipynb` vào notebook mới.
2. Add Input: code mới, đúng version ACCIDENT và Motorcycle của lần train trước, dataset checkpoint `thanhnd2005/checkp-x3ds`.
3. Nếu dùng detector 04 khi xuất cấu hình, gắn thêm output 04 như trước.
4. Bật GPU/Internet. Chạy cell setup; kiểm tra CUDA True.
5. Chạy cell kiểm tra code ở mục 4.6. Nếu chưa có bản sửa scaler, làm mục 9.3 trước khi train.
6. Không chạy cell train mặc định còn `RESUME=None`.

### 9.2. Kiểm tra đường dẫn và nội dung checkpoint

Thêm cell **sau setup và trước train**:

```python
from pathlib import Path
import torch

RESUME = Path('/kaggle/input/datasets/thanhnd2005/checkp-x3ds/last.pt')
assert RESUME.is_file(), f'Không thấy checkpoint: {RESUME}; kiểm tra cây Input.'
checkpoint = torch.load(RESUME, map_location='cpu', weights_only=False)
required = {'model_state_dict', 'optimizer', 'scheduler', 'epoch', 'epochs',
            'history', 'best_model_state_dict'}
assert required.issubset(checkpoint), f'Checkpoint thiếu: {required - checkpoint.keys()}'
for key in ('kind', 'training_schema', 'epoch', 'epochs', 'best_ap', 'bad_epochs',
            'batch_size', 'accumulation', 'workers', 'seed',
            'num_frames', 'crop_size', 'clip_seconds', 'data_sha256'):
    print(f'{key}: {checkpoint.get(key)}')
print('Scaler có trạng thái:', bool(checkpoint.get('scaler')))
print('Số epoch đã hoàn thành:', checkpoint['epoch'] + 1)
print('Số epoch còn lại:', max(0, checkpoint['epochs'] - checkpoint['epoch'] - 1))
```

Chỉ nạp checkpoint do bạn tạo hoặc tin cậy; `weights_only=False` cần thiết cho trạng thái resume hiện tại, bao gồm RNG NumPy/Python.

- Nếu báo không tìm thấy file, dùng cell liệt kê `last.pt` ở mục 13 rồi sao chép đúng đường dẫn. Mount Kaggle có thể khác giữa notebook/version.
- Nếu thiếu optimizer/scheduler/epochs, có thể đã chọn `best.pt` hoặc checkpoint chỉ dùng suy luận; tìm lại `last.pt` của vòng train này.
- `epoch=4` nghĩa là đã xong 5 epoch, lần tiếp theo chạy index 5 (epoch thứ 6).
- `Scaler có trạng thái: False` giải thích lỗi cũ. Thường checkpoint được lưu khi scaler tắt, chẳng hạn chạy CPU; chỉ từ giá trị này chưa thể kết luận chính xác phần cứng lần trước.
- Nếu không còn epoch, không đổi `epochs` để ép resume. Dùng checkpoint tốt nhất để xuất cấu hình/chuyển 07; train thêm với lịch học mới cần thay đổi quy trình riêng.

### 9.3. Sửa lỗi `The source state dict is empty`

**Cách dùng lâu dài:** đóng gói code mới tại Windows (mục 3), cập nhật Input code (mục 4.1), chỉ rõ `CODE_DIR` rồi chạy lại setup và kiểm tra (mục 4.6). Bản mới tự dùng scaler mới nếu trạng thái checkpoint rỗng; vẫn khôi phục model, optimizer, scheduler, epoch và các trạng thái có trong checkpoint.

**Cách sửa ngay trong phiên Kaggle đang mở:** nếu chưa cập nhật Input code, chạy cell sau sau setup. Cell sửa bản trong working, không sửa checkpoint trong Input:

```python
from pathlib import Path
import importlib
import inspect
import src.training.train as training

path = Path(training.__file__).resolve()
assert Path('/kaggle/working') in path.parents, f'Chưa dùng code working: {path}'
code = path.read_text(encoding='utf-8')
old = '        scaler.load_state_dict(state["scaler"])'
new = '''        if scaler.is_enabled():
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            else:
                print("Resume: scaler rong, khoi tao GradScaler moi; khong phai exact numerical resume.")'''
if old in code:
    assert code.count(old) == 1, 'Có nhiều vị trí cần sửa; kiểm tra file train.py.'
    path.write_text(code.replace(old, new), encoding='utf-8')
    print('Đã sửa:', path)
elif '_restore_scaler(scaler, state.get("scaler"))' in code or new in code:
    print('Code đã có xử lý scaler rỗng.')
else:
    raise RuntimeError('Code khác bản hướng dẫn; cập nhật Input code theo mục 4.6.')

importlib.invalidate_caches()
importlib.reload(training)
train_model = training.train_model
loaded_source = inspect.getsource(train_model)
assert ('_restore_scaler(scaler, state.get("scaler"))' in loaded_source
        or 'if state.get("scaler"):' in loaded_source), 'Chưa nạp được hàm đã sửa.'
print('Đã nạp lại train_model từ:', training.__file__)
```

Sau đó tiếp tục 9.4. Không cần xóa checkpoint hay huấn luyện lại từ đầu. Khi dùng bản sửa chuẩn, cảnh báo `Checkpoint has no AMP GradScaler state; using a fresh scaler` là thông báo dự kiến, không phải traceback. Việc khởi tạo scaler mới cho phép tiếp tục train nhưng không bảo đảm kết quả số học giống hệt một lần chạy liên tục.

**Để Save & Run All cũng dùng bản sửa:** cập nhật Input code lâu dài, hoặc giữ cell vá ngay sau setup và trước train. Nếu bỏ cell vá nhưng setup vẫn copy code cũ từ Input trong phiên mới, lỗi sẽ xuất hiện lại.

### 9.4. Tạo lại manifest và audit

Chạy cell `1. Manifest Kaggle tự động` có sẵn trong notebook 06. Nếu cần chép lại, dùng:

```python
import json
from scripts.kaggle_datasets import prepare_accident_video
from scripts.audit_video_manifest import audit

MANIFEST, EVENT_MANIFEST = prepare_accident_video(OUT / 'prepared_data')
DATA_ROOT = MANIFEST.parent
report = audit(MANIFEST, DATA_ROOT, hash_files=False)
(OUT / 'data_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
```

Nếu checkpoint cũ dùng manifest tự gán nhãn khác profile này, hãy gắn và dùng đúng manifest cũ thay vì sinh một manifest khác. `DATA_ROOT` là gốc để giải quyết đường dẫn video tương đối trong manifest; các file video vẫn phải truy cập được trong phiên mới. Audit lại trước khi tiếp tục.

### 9.5. So sánh cấu hình trước khi resume

Chạy sau 9.2 và 9.4:

```python
from src.training.data import manifest_digest
from src.classifiers.video_classifier import VIDEO_SCHEMA

expected = dict(
    kind='video', training_schema='event_anchored_v2',
    preprocess_schema=VIDEO_SCHEMA, data_sha256=manifest_digest(MANIFEST),
    epochs=20, batch_size=4, accumulation=4, workers=2, seed=42,
    num_frames=13, crop_size=182, clip_seconds=4.0,
)
differences = {k: {'checkpoint': checkpoint.get(k), 'current': v}
               for k, v in expected.items() if checkpoint.get(k) != v}
print('Khác biệt:', differences)
assert not differences, 'Đối chiếu lại dữ liệu/cấu hình; chưa chạy cell train.'
del checkpoint  # Giải phóng bản checkpoint trên RAM trước khi train_model nạp lại.
```

Kết quả cần thấy: `Khác biệt: {}`. Đây là cấu hình lời gọi bạn đã gửi. Nếu lần train cũ có batch/accumulation khác, dùng đúng thông số cũ **ở cả cell kiểm tra này và cell train phía dưới**. Giữ cả `patience` của lần trước; checkpoint hiện tại không lưu riêng tham số này. Có thể thay `max_hours` theo thời gian phiên còn lại vì đó là giới hạn thời gian mỗi lần gọi.

Manifest chứa đường dẫn video tuyệt đối; hash tính theo nội dung file. Mount khác hoặc CSV bị ghi lại khác định dạng cũng có thể làm `data_sha256` thay đổi. Đối chiếu manifest đã lưu, mount, version dữ liệu, seed và code. Không sửa hash trong checkpoint hay xóa kiểm tra metadata để ép resume. Checkpoint thiếu `training_schema` phù hợp không được hỗ trợ exact resume bằng quy trình này.

### 9.6. Chạy cell resume duy nhất

**Thay cell train cũ**, không thêm một cell train mới phía sau cell có `RESUME=None`:

```python
from pathlib import Path
from src.training.train import train_model

RESUME = Path('/kaggle/input/datasets/thanhnd2005/checkp-x3ds/last.pt')
assert RESUME.is_file()
BEST = train_model(
    'video', MANIFEST, OUT / 'x3d_kaggle_v1', data_root=DATA_ROOT,
    epochs=20, batch_size=4, accumulation=4, workers=2, patience=5,
    seed=42, num_frames=13, crop_size=182, clip_seconds=4.0,
    resume=RESUME, max_hours=9,
)
print('Best:', BEST)
```

`epochs=20` là **tổng mục tiêu của cả run**, không phải thêm 20 epoch. Vòng lặp tiếp tục từ `checkpoint['epoch'] + 1`. Checkpoint Input chỉ đọc; checkpoint mới được ghi trong `/kaggle/working/accident_project/outputs/x3d_kaggle_v1`.

Nếu thư mục output này còn chứa một run **khác**, dùng thư mục mới và lưu cấu hình trỏ tới `BEST` mới; không trộn best/history của hai run. Nếu đổi tên thư mục output, giữ nguyên tên đó khi upload để 07/08 tìm weights theo YAML.

### 9.7. Kiểm tra và lưu sau resume

1. Chờ cell train kết thúc. Các dòng log mới phải bắt đầu ở epoch tiếp theo; `history.json` gồm lịch sử cũ và mới khi có epoch mới hoàn tất.
2. Chạy cell cuối `import yaml` của notebook 06 để xuất `visual_pipeline.yaml` trỏ tới `BEST`.
3. Chạy kiểm tra file mục 7.4 rồi đóng gói/tải ZIP theo mục 8.2.
4. Giữ output cũ, nhất là `val_predictions.npz` ứng với best trước đó nếu lần resume chưa cải thiện AP.
5. Cập nhật Dataset checkpoint bằng output mới, ghi version và số epoch hoàn thành. Phiên tiếp theo phải chọn `last.pt` của version mới nhất muốn tiếp tục; chọn lại bản cũ sẽ lặp lại phần train kể từ checkpoint cũ.
6. Nếu đã kết thúc run, chuyển notebook 07. `best.pt` dùng suy luận/calibration; `last.pt` dùng resume.

## 10. Notebook 07: calibration và test

1. Tạo accident-07-calibration, import 07 mới.
2. Add Input code, ACCIDENT, Motorcycle, output 06 và output 04 nếu có.
3. Chạy setup.
4. Chạy cell thu điểm: tự tạo manifest, tìm visual_pipeline.yaml, sửa weights và xử lý calibration.
5. Đợi validation_observations.json được tạo.
6. Chạy calibrate_alerts, đọc constraint_met và metrics.
7. Giữ calibration.json và calibrated_pipeline.yaml.
8. Sau khi khóa model/ngưỡng, đặt RUN_FINAL_TEST=True ở cell cuối, chạy test.
9. Notebook tự dùng phần test của JSON, ghi final_test.json. Lưu version/output.

constraint_met=False nghĩa là chưa đạt ràng buộc FAR đặt ra; không báo đã đạt ≤2 lần/giờ. Normal của profile ngắn và ít, FAR/giờ chỉ là quy đổi thăm dò, chưa chứng minh vận hành dài hạn. Nhãn sự cố là thời điểm nên diễn giải latency theo mốc đó.

Không có nhãn vehicle_type đủ để báo recall xe máy riêng. Muốn đánh giá xe máy, bổ sung nhãn và test có đủ vụ thật. Không xem test rồi chỉnh ngưỡng và gọi lại kết quả đó là test độc lập.

### 10.1. Kiểm tra file trước khi rời notebook 07

Sau cell calibration:

```python
import json
for name in ('validation_observations.json', 'calibration.json', 'calibrated_pipeline.yaml'):
    p = OUT / name
    assert p.is_file(), f'Chưa tạo: {p}'
    print(p)
result = json.loads((OUT / 'calibration.json').read_text())
print('Đạt ràng buộc:', result['constraint_met'])
print(json.dumps(result['best']['metrics'], ensure_ascii=False, indent=2))
```

Nếu đã bật và chạy cell test cuối, mở kết quả bằng:

```python
test_result = json.loads((OUT / 'final_test.json').read_text())
print(json.dumps(test_result['metrics'], ensure_ascii=False, indent=2))
```

File `final_test.json` không xuất hiện khi `RUN_FINAL_TEST=False`; đó là hành vi dự kiến. Lưu các file này cùng report/manifest/environment của 07. Khi sang 08, gắn output 07 để lấy ngưỡng và output 06 để lấy weights X3D.

## 11. Notebook 08: demo có video sẵn

1. Tạo accident-08-demo, import 08 mới.
2. Add Input code, ACCIDENT, Motorcycle, output 07, output 06 và output 04 nếu có.
3. Bật GPU/Internet, chạy setup.
4. Chạy cell cấu hình: tìm calibrated_pipeline.yaml, sửa weights các nhánh bật.
5. Chạy cell video: tự chọn một clip tai nạn test, in đường dẫn.
6. Đợi annotated.mp4, events.json và bản H.264 nếu được tạo.
7. Xem cảnh báo, đối chiếu video gốc, lưu/download output.

Muốn đổi video, gán lại VIDEO=Path('đường dẫn thật') ngay sau phần tự chọn và trước process_video. Không chỉnh ngưỡng trên video test để cải thiện báo cáo test. X3D toàn cảnh không tự định vị xe gây tai nạn; bbox xe hiện diện không có nghĩa xe đó va chạm.

Gradio tùy chọn: RUN_APP=True trong phiên tương tác; SHARE=True nếu muốn URL public tạm thời. Nếu tunnel lỗi, dùng video xuất. Trước Save & Run All đặt RUN_APP=False. App dừng khi phiên Kaggle dừng; webcam 0 của server không phải webcam máy bạn.

### 11.1. Xem và tải kết quả demo

1. Chờ cell `pipeline.process_video(...)` hoàn tất; video được hiển thị bởi cell notebook khi bước chuyển đổi tương thích trình duyệt thành công.
2. Nếu khung video không phát, xem biến `browser_video` được in ở cell dưới và tải file đó qua Output để mở trên máy.
3. Mở `events.json` để xem cảnh báo. Danh sách `[]` nghĩa là không phát cảnh báo với cấu hình hiện tại; không tự suy ra video chắc chắn bình thường.
4. Tải `annotated.mp4`, file video được `browser_video` trỏ tới nếu khác, `events.json`, `demo_pipeline.yaml` và `environment.txt` trước khi dừng phiên.

```python
print('Video gốc:', VIDEO)
print('Video để xem:', browser_video)
print('Cấu hình:', RUNTIME_CONFIG)
print((OUT / 'events.json').read_text())
```

## 12. Nhánh 09 và 05

### 12.1. Notebook 09: bbox sự cố có sẵn

1. Import 09, Add Input code và picekl/accident.
2. Chạy setup và dataset. Adapter mở video ở accident_time, lấy một frame và chuyển x1/y1/x2/y2 gốc thành bbox YOLO. Nếu timestamp đúng bằng thời lượng video (ví dụ `PVYTq0m-OR0_00.mp4`), dùng frame cuối và ghi vào `recovered_frames` trong `prepared_incident/dataset_report.json`. Nếu seek thất bại, adapter mở lại video và đọc tuần tự tới frame cần lấy. Notebook bật `skip_unreadable=True`: clip vẫn không giải mã được bị loại và được ghi trong `skipped_unreadable`; kiểm tra số lượng theo split và danh sách này trước khi train. Timestamp vượt thời lượng, bbox sai hoặc thiếu file vẫn báo lỗi. Đặt `skip_unreadable=False` nếu muốn dừng ngay khi gặp clip không giải mã được.
3. Chỉ có lớp collision; không tạo nhãn fallen_bike hoặc bbox phương tiện giả.
4. Split cùng nhóm nguồn như X3D, nhóm calibration giữ ngoài train/val detector.
5. Audit → smoke một epoch → train đầy đủ với tên run riêng.
6. Lưu checkpoint và incident_pipeline.yaml.
7. Muốn kết hợp, cập nhật riêng block incident_detector vào visual_pipeline.yaml đang dùng; không thay toàn bộ YAML vì sẽ mất nhánh khác.
8. Chạy lại 07 sau khi thêm nhánh.

Không lan bbox một thời điểm sang mọi frame. Dữ liệu tạo ra chưa có ảnh normal/background; cần hard negatives và đánh giá báo nhầm trước triển khai. Trích khoảng hai nghìn frame tốn thời gian và dung lượng working.

### 12.2. Notebook 05: cần pairs.csv thật

1. Notebook đã dùng chung manifest Kaggle nhưng không có nhãn ID cặp track.
2. Bật MAKE_PREVIEWS=True, chạy preview với detector/config định dùng.
3. Xem preview và gán pairs.csv: clip_id,track_a,track_b,start_sec,end_sec.
4. Add Input CSV đó hoặc lưu tại OUT/pairs.csv để thử trong phiên hiện tại.
5. Chạy trích xuất motion_v2.npz rồi train; bật LSTM trong YAML kết hợp, hiệu chuẩn lại 07.

Không có pairs.csv thì bỏ qua 05. Không gán mọi cặp xe trong clip tai nạn là dương; một xe tự ngã không nhất thiết có cặp phù hợp.

## 13. Xử lý lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| Không tìm metadata-real.csv | Gắn Dataset picekl/accident, không phải competition; kiểm tra Data Explorer |
| Không tìm CSV motorcycle | Gắn đúng tác giả mexwell; cần filename/case/duration |
| Nhiều code/config/metadata phù hợp | Gỡ bản Input cũ hoặc truyền đường dẫn cụ thể |
| Unexpected schema/classes | Kiểm tra version; không đổi names tùy ý khi chưa remap ID nhãn |
| Cannot decode video hoặc timestamp ngoài duration | Kiểm tra file được báo; không im lặng bỏ qua video lỗi |
| CUDA False | Bật GPU, kiểm tra hạn mức, restart rồi chạy setup |
| OOM | Run mới batch2/accum8 cho X3D, batch4/2 cho YOLO; giải phóng model cũ |
| Pip/pretrained lỗi | Kiểm tra Internet; offline phải chuẩn bị wheels/weights tương thích |
| Không thấy checkpoint khi 07/08 | Gắn output weights gốc 06/04, không chỉ YAML 07 |
| Nhiều weights cùng run | Chỉ gắn đúng version hoặc sửa YAML rõ ràng |
| Resume metadata mismatch | Kiểm tra manifest bytes, mount, code, version data và siêu tham số |
| `The source state dict is empty` | Làm mục 9.3: dùng bản sửa scaler, reload module rồi chạy lại cell resume |
| Vẫn lỗi scaler sau khi sửa file | Kiểm tra `training.__file__`, gọi `importlib.reload(training)` và gán lại `train_model`; kiểm tra setup có copy lại code cũ không |
| `Keep epochs unchanged for exact resume` | Đặt epochs bằng `checkpoint['epochs']`, không đặt bằng số epoch còn lại |
| `KeyError: optimizer` / `scheduler` khi resume | Kiểm tra đã chọn `last.pt` có trạng thái train, không dùng checkpoint inference |
| Setup yêu cầu `CODE_DIR` | Làm mục 4.6; chọn đúng root code Input, sửa ngay dòng gán trong cell setup |
| `NameError: MANIFEST` / `OUT` / `BEST` | Chạy cell setup, manifest, train đúng thứ tự; kernel mới không giữ biến của phiên cũ |
| Không có log batch khi train | Vòng lặp chỉ in sau mỗi epoch; kiểm tra trạng thái phiên và tài nguyên trước khi kết luận bị treo |
| Không thấy `last.pt` mới sau resume | Kiểm tra checkpoint đã đủ tổng epochs chưa; chỉ lưu last mới khi có epoch mới hoàn tất |
| 04 không có test | Giữ RUN_FINAL_TEST=False, chuẩn bị test độc lập |
| 04 trùng ảnh giữa split | Sửa split/dữ liệu, không đổi source_id để che lỗi |
| 05 thiếu pairs.csv | Gán nhãn trên preview hoặc bỏ qua LSTM |
| Read-only file system | Ghi vào OUT/working, không ghi vào Input |
| Thiếu nhãn motorcycle | Profile chưa có vehicle_type; chưa báo recall xe máy riêng |
| FAR thấp nhưng ít normal | Bổ sung normal CCTV dài để đánh giá chắc chắn hơn |

Cell kiểm tra đường dẫn:

```python
from pathlib import Path
for pattern in ('metadata-real.csv', 'train.csv', 'classes.txt', 'best.pt', 'last.pt'):
    print('\n', pattern)
    for path in Path('/kaggle/input').rglob(pattern):
        print(path)
```

Muốn chỉ định root thủ công:

```python
MANIFEST, EVENT_MANIFEST = prepare_accident_video(
    OUT / 'prepared_data',
    accident_root=Path('/kaggle/input/accident'),
    normal_root=Path('/kaggle/input/motorcycle-accident-video-dataset'),
)
```

Thay bằng mount thật: accident_root chứa metadata-real.csv, normal_root chứa train.csv. Không dùng đường dẫn Windows trên Kaggle.

## 14. Checklist hoàn tất

- [ ] Code có kaggle_datasets.py, notebook import là bản mới.
- [ ] X3D dùng code có xử lý scaler rỗng; đã reload module sau khi vá trong phiên.
- [ ] Nếu resume: đọc checkpoint, so sánh metadata thành công, chỉ có một cell train hoạt động.
- [ ] Add Input đúng dataset/tác giả/version.
- [ ] Đọc report split, nhãn point và nhóm bị loại.
- [ ] Smoke thành công trước train đầy đủ; không resume khác schema.
- [ ] Lưu weights, manifests, environment, audit, YAML ngoài phiên tương tác.
- [ ] Notebook sau có đủ weights gốc, không chỉ YAML.
- [ ] Calibration tách khỏi val chọn checkpoint, test không dùng tune.
- [ ] Báo cáo nói rõ khác miền CCTV/dashcam, thiếu loại xe và normal ngắn.
- [ ] Video/JSON demo tải về và mở kiểm tra được.

Triển khai: [adapter Kaggle](../scripts/kaggle_datasets.py), [script sinh notebook](../scripts/build_kaggle_notebooks.py), [kiểm thử](../tests/test_kaggle_datasets.py). Tham khảo [báo cáo nền tảng dự án](ket-qua-toi-uu-20261106.md). Quy trình chạy thành công chưa thay thế kiểm chứng chất lượng trên CCTV thực tế.
