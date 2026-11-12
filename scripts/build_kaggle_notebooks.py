"""Generate maintained notebooks; training logic is shared with runtime in src/."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = (ROOT / 'scripts/notebook_setup.py').read_text(encoding='utf-8')
INTRO = """## Môi trường
Add Input mã nguồn, dữ liệu và checkpoint; chọn GPU T4 x2. Mặc định dùng GPU 0.
Hai T4 có bộ nhớ riêng, không tự cộng thành một GPU 32 GB. Bật Internet cho cài thư viện/pretrained.
Không thay torch/torchvision CUDA của Kaggle. Input chỉ đọc; output ghi /kaggle/working.
Các profile tự tìm dataset đã Add Input. Xem docs/huong-dan-kaggle-tung-buoc.md.
Thông số là điểm xuất phát để đo trên validation, chưa phải tối ưu đã được chứng minh.
"""
def md(s): return dict(cell_type='markdown', metadata={}, source=s.splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, source=s.splitlines(True), execution_count=None, outputs=[])
def save(name, title, cells):
    cells = [md(title), md(INTRO), code(BOOTSTRAP)] + cells
    for i,c in enumerate(cells): c['id']=f'cell-{i:03d}'
    n=dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.11'}})
    (ROOT/'notebooks'/name).write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

def main():
    save('00_template_colab_kaggle.ipynb','# 00 — Môi trường Kaggle/local',[
        md('Lưu phiên bản notebook và tải checkpoint mỗi phiên. Kaggle không phải máy chủ 24/7. Colab/local dùng cùng mã nguồn; tự chọn thư mục lưu bền vững.')])
    for incident in (False,True):
        task='incident' if incident else 'vehicles'
        cells=[
            md('## 1. Kiểm tra dataset\nCùng source_id chỉ thuộc một split; không lấy test làm val. Cần groups.csv: image_path,source_id,split. Audit không sửa dữ liệu nguồn.'),
            code(f"""from src.training.yolo_data import audit_yolo_dataset
DATA_YAML = Path('/kaggle/input/YOUR_{task.upper()}_DATASET/data.yaml')
DATA_ROOT = DATA_YAML.parent
GROUPS_CSV = DATA_ROOT / 'groups.csv'
assert DATA_YAML.is_file(), 'Sửa DATA_YAML thành đường dẫn thật.'
NORMALIZED_YAML, audit = audit_yolo_dataset(DATA_YAML, OUT / '{task}_data.yaml', GROUPS_CSV, DATA_ROOT)
print(json.dumps(audit, ensure_ascii=False, indent=2))
"""),
            md('## 2. Train / resume\nSmoke test 1 epoch trước. 80 epoch có thể vượt một phiên; giữ last.pt để resume. So sánh imgsz 640/768/960 theo recall xe máy nhỏ và VRAM.'),
            code(f"""from ultralytics import YOLO
BASE_WEIGHTS = 'yolo11s.pt'  # Offline: checkpoint đã Add Input.
RESUME = None              # last.pt của chính lần train này.
IMAGE_SIZE, BATCH_SIZE, EPOCHS = 768, 8, 80  # OOM: batch 8 -> 4.
RUN_NAME = '{task}_yolo11s'
model = YOLO(str(RESUME) if RESUME else BASE_WEIGHTS)
if RESUME:
    results = model.train(resume=True, device=0, workers=2)
else:
    results = model.train(data=str(NORMALIZED_YAML), epochs=EPOCHS, patience=15,
        imgsz=IMAGE_SIZE, batch=BATCH_SIZE, device=0 if torch.cuda.is_available() else 'cpu',
        workers=2, amp=True, cache=False, optimizer='AdamW', lr0=0.001, lrf=0.01,
        weight_decay=0.0005, warmup_epochs=3, cos_lr=True, seed=42, deterministic=True,
        mosaic={0.0 if incident else 0.3}, close_mosaic=10, mixup=0.0, flipud=0.0, fliplr=0.5,
        degrees=0.0, scale=0.3, hsv_v=0.25, save=True, save_period=5,
        project=str(OUT / 'yolo'), name=RUN_NAME, exist_ok=False, plots=True)
BEST = Path(model.trainer.save_dir) / 'weights/best.pt'
print('Best:', BEST, '| Resume:', BEST.with_name('last.pt'))
"""),
            md('## 3. Đánh giá\nKhông so mAP giữa hai hệ class khác nhau khi chưa remap ground truth.'),
            code("""best_model = YOLO(str(BEST))
metrics = best_model.val(data=str(NORMALIZED_YAML), split='val', imgsz=IMAGE_SIZE, batch=BATCH_SIZE)
print(metrics.results_dict, best_model.names, metrics.box.maps)
RUN_FINAL_TEST = False  # Sau khi khóa mô hình/tham số.
if RUN_FINAL_TEST:
    test = best_model.val(data=str(NORMALIZED_YAML), split='test', imgsz=IMAGE_SIZE, batch=BATCH_SIZE)
    (OUT / (RUN_NAME + '_test.json')).write_text(json.dumps(test.results_dict, indent=2))
""")]
        export="import yaml\ncfg = yaml.safe_load(Path('configs/default.yaml').read_text())\n"
        if incident:
            export+="cfg['incident_detector'].update(enabled=True, weights=str(BEST), class_names=[n for n in best_model.names.values() if n in {'accident','collision','fallen_bike'}])\nassert cfg['incident_detector']['class_names'], 'Chuẩn hóa tên lớp sự cố từ annotation.'\n"
        else:
            export+="cfg['detector'].update(weights=str(BEST), classes=[i for i,n in best_model.names.items() if n in {'person','bicycle','car','motorcycle','motorbike','bus','truck'}], img_size=IMAGE_SIZE)\nassert cfg['detector']['classes'], 'Kiểm tra tên lớp phương tiện.'\n"
        export+=f"(OUT / '{task}_pipeline.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))\n"
        cells += [md('## 4. Xuất cấu hình\nGiữ best.pt, last.pt, audit, results.csv và environment.txt.'),code(export)]
        save('09_yolo_accident_finetune.ipynb' if incident else '04_yolo_finetune.ipynb',
             '# 09 — Nhánh riêng nhận diện vùng sự cố / xe máy ngã\nKhông dùng ảnh chỉ gán accident để train chung 8 lớp rồi coi xe chưa gán nhãn là background. Ảnh tĩnh cần xác nhận bằng video.' if incident else
             '# 04 — Nhận diện phương tiện và xe máy\nID lớp lấy từ checkpoint; không dùng COCO IDs cho dataset 6 lớp.',cells)
    save('06_x3d_finetune.ipynb','# 06 — X3D-S nhận diện sự cố theo thời gian\nKiến trúc và tiền xử lý dùng chung với runtime. Không fallback trọng số ngẫu nhiên.',[
        md('## 1. Manifest\nSCAD là baseline nhỏ, ảnh thấp; cần thêm CCTV có xe máy và hard negatives. source_id suy từ filename phải kiểm tra với footage gốc.'),
        code("""from src.training.data import read_manifest
from scripts.prepare_video_manifest import prepare_scad
MANIFEST = Path('/kaggle/input/YOUR_DATASET/video_manifest.csv')
DATA_ROOT = MANIFEST.parent
PREPARE_SCAD = False
if PREPARE_SCAD:
    SCAD_ROOT = Path('/kaggle/input/YOUR_SCAD_DATASET')
    MANIFEST = OUT / 'scad_manifest.csv'
    prepare_scad(SCAD_ROOT, MANIFEST)
    DATA_ROOT = SCAD_ROOT
rows = read_manifest(MANIFEST, DATA_ROOT)
print(rows.groupby(['split','label']).size())
print(rows.groupby('split').source_id.nunique())
"""),
        md('## 2. Train\n13 frame RGB 182×182 letterbox toàn cảnh, clip 4 giây. Head warm-up 2 epoch rồi fine-tune backbone; AdamW, AMP, accumulation, PR-AUC val, early stopping. Batch4×accum4=16; OOM: batch2×accum8.'),
        code("""from src.training.train import train_model
# Long positive clips require event_start_sec/event_end_sec.
# Run scripts.audit_video_manifest first; see docs/ket-qua-toi-uu-20261106.md.
RESUME = None  # last.pt cùng manifest/thiết lập; giữ epochs khi resume.
BEST = train_model('video', MANIFEST, OUT / 'x3d_v2', data_root=DATA_ROOT,
    epochs=20, batch_size=4, accumulation=4, workers=2, patience=5,
    num_frames=13, crop_size=182, clip_seconds=4.0, resume=RESUME, max_hours=9)
print('Best:', BEST)
"""),
        code("""import yaml
cfg = yaml.safe_load(Path('configs/default.yaml').read_text())
# Để dùng detector từ 04: đọc vehicles_pipeline.yaml thay default.yaml.
cfg['classifiers']['visual_x3d'].update(enabled=True, weights=str(BEST), inference_interval_seconds=0.5)
cfg['classifiers']['rule_based']['allow_motion_only'] = False
(OUT / 'visual_pipeline.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
print('Tiếp theo 07 hiệu chuẩn trên video liên tục, rồi 08 demo.')
""")])
    save('05_lstm_training.ipynb','# 05 — LSTM quỹ đạo (tùy chọn)\nƯu tiên 04 → 06 → 07 → 08. Không gán tai nạn cho mọi cặp xe trong video dương tính.',[
        md('## 1. Preview và nhãn cặp\npairs.csv: clip_id,track_a,track_b,start_sec,end_sec. Timestamp theo video gốc; IDs từ preview của đúng detector/cấu hình. Chỉ cặp va chạm là dương; cặp trong clip bình thường là âm.'),
        code("""from src.training.motion import extract_motion_features
MANIFEST = Path('/kaggle/input/YOUR_DATASET/video_manifest.csv')
DATA_ROOT = MANIFEST.parent
PAIR_ANNOTATIONS = Path('/kaggle/input/YOUR_DATASET/pairs.csv')
CONFIG = 'configs/default.yaml'  # hoặc vehicles_pipeline.yaml; tắt LSTM/X3D.
MAKE_PREVIEWS = False
if MAKE_PREVIEWS:
    extract_motion_features(MANIFEST, CONFIG, OUT / 'unused.npz', data_root=DATA_ROOT,
                            preview_dir=OUT / 'tracking_previews')
"""),
        code("""assert PAIR_ANNOTATIONS.is_file(), 'Gán nhãn cặp trên preview trước, hoặc bỏ qua LSTM.'
FEATURES = extract_motion_features(MANIFEST, CONFIG, OUT / 'motion_v2.npz',
    pairs_csv=PAIR_ANNOTATIONS, data_root=DATA_ROOT)
"""),
        md('## 2. Train đúng 15 đặc trưng runtime\nGiữ source_id split. Cache thiếu schema/source_id bị từ chối.'),
        code("""from src.training.train import train_model
BEST = train_model('lstm', FEATURES, OUT / 'lstm_v2', epochs=40, batch_size=64,
    accumulation=1, workers=0, patience=7, max_hours=3, resume=None)
print('Best:', BEST)
"""),
        md('Bật classifiers.lstm.enabled, trỏ weights tới best.pt mới và giữ detector/cấu hình trích xuất. Chạy lại 07 để so X3D với fusion; thêm nhánh không tự đảm bảo tốt hơn.')])
    save('07_fusion_training.ipynb','# 07 — Hiệu chuẩn fusion và cảnh báo bằng video thật\nReplay sự kiện thật; so X3D với weighted fusion. Không tạo điểm số giả; không dùng test để chọn tham số.',[
        md('## 1. Thu điểm số thật\nCần video dài có timestamp va chạm và video bình thường liên tục, độc lập với train/test. Clip 4 giây không đủ đo FAR/h và latency. Mẫu: configs/event_manifest.example.json.'),
        code("""from scripts.collect_validation import collect_validation
CONFIG = OUT / 'visual_pipeline.yaml'  # hoặc YAML đã Add Input từ 06.
EVENT_MANIFEST = Path('/kaggle/input/YOUR_VALIDATION/event_manifest.json')
VIDEO_ROOT = EVENT_MANIFEST.parent
records = collect_validation(EVENT_MANIFEST, VIDEO_ROOT, CONFIG, OUT / 'validation_observations.json')
"""),
        md('## 2. Chọn tham số\nFAR≤2/giờ là mục tiêu, chưa phải kết quả đã đạt. Nếu không đạt, cần hard negatives/nhãn tốt hơn. Kiểm tra recall xe máy và latency p95 trước khi chốt.'),
        code("""import yaml
from src.training.evaluation import calibrate_alerts
cfg = yaml.safe_load(Path(CONFIG).read_text())
calibration = calibrate_alerts(records, cfg['postprocessing'], max_far=2.0)
print('Đạt ràng buộc FAR:', calibration['constraint_met'])
print(json.dumps(calibration['best']['metrics'], ensure_ascii=False, indent=2))
(OUT / 'calibration.json').write_text(json.dumps(calibration, ensure_ascii=False, indent=2))
cfg['postprocessing'] = calibration['best']['postprocessing']
cfg['fusion'] = calibration['best']['fusion']
(OUT / 'calibrated_pipeline.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
"""),
        md('## 3. Test cuối cùng\nBáo P/R/F1 theo sự kiện, FAR trên video bình thường, latency p50/p95, recall motorcycle/car/bus/truck/bicycle. Clip AUC không thay các chỉ số này.'),
        code("""RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    from scripts.evaluate import evaluate_system
    TEST_MANIFEST = Path('/kaggle/input/YOUR_HELDOUT_TEST/event_manifest.json')
    evaluate_system(TEST_MANIFEST, TEST_MANIFEST.parent, OUT / 'calibrated_pipeline.yaml',
                    output=OUT / 'final_test.json')
""")])
    save('08_demo.ipynb','# 08 — Demo Kaggle và xuất video/nhật ký\nGradio dùng link tạm nếu mạng cho phép; app dừng khi phiên Kaggle dừng.',[
        code("""import yaml
CONFIG = Path('/kaggle/input/YOUR_MODELS/calibrated_pipeline.yaml')
# Chưa train: CONFIG = WORK_DIR / 'configs/default.yaml' (chỉ baseline quy tắc).
cfg = yaml.safe_load(CONFIG.read_text())
# Sửa weights theo mount thật, ví dụ:
# cfg['classifiers']['visual_x3d']['weights'] = '/kaggle/input/YOUR_MODELS/x3d_v2/best.pt'
RUNTIME_CONFIG = OUT / 'demo_pipeline.yaml'
RUNTIME_CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))
"""),
        md('## 1. Chạy trực tiếp, không phụ thuộc tunnel'),
        code("""from src.pipeline import AccidentDetectionPipeline
import gc
import time
VIDEO = Path('/kaggle/input/YOUR_DEMO/traffic.mp4')
RAW_VIDEO = OUT / 'annotated.mp4'
pipeline = AccidentDetectionPipeline(RUNTIME_CONFIG)
print('Pipeline device:', pipeline.device, flush=True)
print('Đang xử lý video. File MP4 hoàn tất khi vòng lặp kết thúc.', flush=True)
progress_state = {'last': 0.0}
def report_progress(index, total, alert):
    now = time.monotonic()
    if now - progress_state['last'] >= 5 or index + 1 == total:
        print(f'Đã xử lý {index + 1}/{total or "?"} frame', flush=True)
        progress_state['last'] = now

try:
    events = pipeline.process_video(str(VIDEO), str(RAW_VIDEO), callback=report_progress)
    (OUT / 'events.json').write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding='utf-8')
finally:
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
print('Đã ghi video:', RAW_VIDEO, flush=True)
print('Cảnh báo cần đối chiếu:', len(events))
"""),
        md('## 2. Xuất và xem video kết quả\nChạy sau khi xử lý xong. Nếu chỉ lỗi xuất/hiển thị, chạy lại riêng cell này, không cần chạy lại mô hình. Video đầy đủ nằm trong thư mục `outputs`; trên Kaggle tải từ bảng Files/Output tại `/kaggle/working/accident_project/outputs/annotated_h264.mp4`.'),
        code("""from pathlib import Path
from demo.app import convert_to_browser_h264
from IPython.display import Video, FileLink, display
import os

# Có thể chạy lại cell này sau khi khởi động lại kernel nếu video gốc vẫn còn.
EXPORT_DIR = Path('/kaggle/working/accident_project/outputs') if Path('/kaggle').exists() else Path(globals().get('OUT', 'outputs'))
ENCODE_TIMEOUT = 900  # Tăng hoặc đặt None cho video dài.
print('Đang chuyển video sang H.264 để xem trên trình duyệt...', flush=True)
browser_video = Path(convert_to_browser_h264(EXPORT_DIR / 'annotated.mp4', timeout=ENCODE_TIMEOUT))
size_mb = browser_video.stat().st_size / 2**20
print(f'Đã xuất: {browser_video} ({size_mb:.1f} MiB)', flush=True)
for result_file in (browser_video, EXPORT_DIR / 'events.json'):
    if result_file.is_file():
        try:
            display(FileLink(os.path.relpath(result_file, Path.cwd())))
        except ValueError:  # Windows: output may be on another drive.
            print('File kết quả:', result_file)
print('Nếu liên kết không mở được, tải file trong bảng Files/Output của Kaggle.')
# Nhúng dữ liệu: đường dẫn tuyệt đối trong máy Kaggle không phải URL của trình duyệt.
MAX_EMBED_MB = 50
if size_mb <= MAX_EMBED_MB:
    display(Video(filename=str(browser_video), embed=True, mimetype='video/mp4', width=960))
else:
    print('Video lớn: tải MP4 đầy đủ từ Files/Output để xem; bỏ qua nhúng để tránh quá tải notebook.')
"""),
        md('## 3. Gradio\nChạy trong phiên tương tác, không trong Save & Run All. SHARE=True tạo URL public tạm thời. Camera index 0 ở Kaggle không phải webcam máy bạn. Tunnel bị chặn: dùng output trực tiếp.'),
        code("""import importlib
demo_module = importlib.import_module('demo.app')
RUN_APP = False  # True khi mở demo tương tác.
SHARE = False    # True nếu muốn URL public Gradio trên Kaggle.
if RUN_APP:
    if 'app' in globals():
        app.close()  # Giải phóng server cũ khi chạy lại cell.
    demo_module = importlib.reload(demo_module)  # Lấy demo/app.py mới sau khi chạy lại setup.
    print('App code:', demo_module.__file__)
    app = demo_module.build_app(str(RUNTIME_CONFIG))
    app.queue(default_concurrency_limit=1).launch(
        share=SHARE, inline=True, prevent_thread_lock=True,
        allowed_paths=[str(demo_module.WORK_ROOT.resolve())],
    )
""")])
def apply_kaggle_profiles():
    """Keep dataset configuration in the generator so rebuilding is reproducible."""
    video_setup = """from scripts.kaggle_datasets import prepare_accident_video
# Add Input: picekl/accident + aryashah2k/highway-traffic-videos-dataset.
# Roots are discovered from verified CSV schemas, including nested Kaggle mounts.
MANIFEST, EVENT_MANIFEST = prepare_accident_video(OUT / 'prepared_data')
DATA_ROOT = MANIFEST.parent  # Manifest contains resolved video paths.
from scripts.audit_video_manifest import audit
report = audit(MANIFEST, DATA_ROOT, hash_files=False)
(OUT / 'data_audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
"""
    for name in ('00_template_colab_kaggle', '04_yolo_finetune', '05_lstm_training',
                 '06_x3d_finetune', '07_fusion_training', '08_demo', '09_yolo_accident_finetune'):
        path = ROOT / 'notebooks' / (name + '.ipynb')
        notebook = json.loads(path.read_text(encoding='utf-8'))
        cells = notebook['cells']
        cells.insert(1, md('## Dataset Kaggle đã cấu hình\n'
            'Nguồn chính: [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident). '
            '00/06/07/08: Add Input `picekl/accident` và `aryashah2k/highway-traffic-videos-dataset`. '
            '04: `nadinpethiyagoda/vehicle-dataset-for-yolo`. 09: `picekl/accident`. '
            'Chỉ upload dataset mã nguồn; không cần tải video về máy. '
            'Negative dùng video CCTV cao tốc giám sát tĩnh (aryashah2k/highway-traffic-videos-dataset) '
            'cùng góc nhìn để khắc phục domain shortcut so với dashcam trước đây. '
            'Nhãn thời điểm va chạm được mã hóa khoảng một frame, không phải thời lượng sự cố.'))
        if name.startswith('00'):
            cells += [md('## Chuẩn bị manifest và kiểm tra dữ liệu'), code(video_setup)]
        for cell in cells:
            if cell['cell_type'] != 'code':
                prose = ''.join(cell['source'])
                if name.startswith('06') and 'SCAD là baseline' in prose:
                    prose = ('## 1. Manifest Kaggle tự động\nACCIDENT real + Highway CCTV traffic. '
                             'Giữ official test; tách train/val/calibration theo nguồn. '
                             'Nhãn point được mã hóa một frame. Đọc dataset_report.json về nguồn và kiểm tra cân bằng.')
                if name.startswith('04') and 'Cần groups.csv:' in prose:
                    prose = ('## 1. Dataset xe sáu lớp\nAdapter tạo groups.csv theo hash ảnh vì nguồn không có recording IDs. '
                             'Giữ train/valid tác giả; audit chỉ kiểm tra trùng byte, chưa chứng minh độc lập recording. Không có test riêng.')
                if name.startswith('09') and 'Cần groups.csv:' in prose:
                    prose = ('## 1. Bbox va chạm ACCIDENT\nTự trích một frame tại accident_time và bbox gốc. '
                             'Một lớp collision, không có fallen_bike; chưa có ảnh normal/background. '
                             'Giữ các nguồn calibration ngoài train/val của detector. '
                             'Timestamp đúng cuối video dùng frame cuối; lỗi seek được thử lại bằng đọc tuần tự. '
                             'Clip không giải mã được sẽ được bỏ qua và ghi trong dataset_report.json; kiểm tra báo cáo trước khi train.')
                if name.startswith('07') and 'Clip 4 giây không đủ' in prose:
                    prose += '\nProfile dùng normal CCTV: FAR/h và latency phản ánh độ tin cậy thực tế của camera giám sát.'
                cell['source'] = prose.splitlines(True)
                continue
            s = ''.join(cell['source'])
            if name.startswith(('04', '09')) and 'DATA_YAML = ' in s:
                adapter = 'prepare_incident_yolo' if name.startswith('09') else 'prepare_vehicle_yolo'
                task = 'incident' if name.startswith('09') else 'vehicles'
                decode_options = ', skip_unreadable=True' if name.startswith('09') else ''
                s = f"""from scripts.kaggle_datasets import {adapter}
from src.training.yolo_data import audit_yolo_dataset
DATA_YAML = {adapter}(OUT / 'prepared_{task}'{decode_options})
DATA_ROOT = DATA_YAML.parent
GROUPS_CSV = DATA_ROOT / 'groups.csv'
NORMALIZED_YAML, audit = audit_yolo_dataset(DATA_YAML, OUT / '{task}_data.yaml', GROUPS_CSV, DATA_ROOT)
print(json.dumps(audit, ensure_ascii=False, indent=2))
"""
            if name.startswith('04'):
                s = s.replace("if RUN_FINAL_TEST:", "if RUN_FINAL_TEST:\n    raise ValueError('Dataset vehicle chỉ có train/val; cần test độc lập trước.')")
                s = s.replace("img_size=IMAGE_SIZE)", "img_size=IMAGE_SIZE, class_names=list(best_model.names.values()))")
            if name.startswith('06') and 'PREPARE_SCAD' in s:
                s = video_setup
            if name.startswith('06') and "OUT / 'x3d_v2'" in s:
                s = s.replace("OUT / 'x3d_v2'", "OUT / 'x3d_kaggle_v1'")
            if name.startswith('06') and "cfg = yaml.safe_load(Path('configs/default.yaml').read_text())" in s:
                s = s.replace("cfg = yaml.safe_load(Path('configs/default.yaml').read_text())", """from scripts.kaggle_datasets import restore_config
vehicle_configs = sorted(Path('/kaggle/input').rglob('vehicles_pipeline.yaml'))
if len(vehicle_configs) > 1:
    raise ValueError('Chỉ gắn một output YOLO hoặc chọn cấu hình cụ thể.')
if vehicle_configs:
    base = restore_config(vehicle_configs[0], OUT / 'vehicles_pipeline.yaml', WORK_DIR)
else:
    base = Path('configs/default.yaml')  # COCO pretrained if 04 was skipped.
cfg = yaml.safe_load(base.read_text())""")
            if name.startswith('07') and 'records = collect_validation' in s:
                s = video_setup + """from scripts.kaggle_datasets import unique_file, restore_config
from scripts.collect_validation import collect_validation
CONFIG = restore_config(unique_file('visual_pipeline.yaml'), OUT / 'visual_pipeline.yaml', WORK_DIR)
VIDEO_ROOT = MANIFEST.parent
records = collect_validation(EVENT_MANIFEST, VIDEO_ROOT, CONFIG, OUT / 'validation_observations.json')
"""
            if name.startswith('07'):
                s = s.replace("Path('/kaggle/input/YOUR_HELDOUT_TEST/event_manifest.json')", 'EVENT_MANIFEST')
            if name.startswith('08') and 'RUNTIME_CONFIG =' in s:
                s = """from scripts.kaggle_datasets import unique_file, restore_config
CONFIG = unique_file('calibrated_pipeline.yaml')
RUNTIME_CONFIG = restore_config(CONFIG, OUT / 'demo_pipeline.yaml', WORK_DIR)
"""
            if name.startswith('08') and "VIDEO = Path('/kaggle/input/YOUR_DEMO/traffic.mp4')" in s:
                s = s.replace("VIDEO = Path('/kaggle/input/YOUR_DEMO/traffic.mp4')", """from scripts.kaggle_datasets import prepare_accident_video
_, EVENT_MANIFEST = prepare_accident_video(OUT / 'prepared_data')
items = json.loads(EVENT_MANIFEST.read_text())
VIDEO = Path(next(i['video_file'] for i in items if i['split'] == 'test' and i['events']))
print('Demo video:', VIDEO)  # Replace VIDEO to inspect another clip; don't tune on test.
""")
            if name.startswith('05') and 'PAIR_ANNOTATIONS =' in s:
                s = s.replace("MANIFEST = Path('/kaggle/input/YOUR_DATASET/video_manifest.csv')\nDATA_ROOT = MANIFEST.parent", video_setup)
                s = s.replace("PAIR_ANNOTATIONS = Path('/kaggle/input/YOUR_DATASET/pairs.csv')", "pair_files = sorted(Path('/kaggle/input').rglob('pairs.csv'))\nif len(pair_files) > 1: raise ValueError('Chọn một pairs.csv cụ thể.')\nPAIR_ANNOTATIONS = pair_files[0] if pair_files else OUT / 'pairs.csv'")
            cell['source'] = s.splitlines(True)
        if name.startswith('05'):
            cells.insert(2, md('**Tùy chọn, chưa thể train tự động:** các dataset đã chọn không có ID cặp track. '
                               'Cần gán `pairs.csv` từ preview. Bỏ qua 05 trong lộ trình mặc định.'))
        for i, cell in enumerate(cells):
            cell['id'] = f'cell-{i:03d}'
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
    apply_kaggle_profiles()
