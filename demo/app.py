"""Kaggle/local video demo with configurable alerts and downloadable evidence."""
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
WORK_ROOT = Path("/kaggle/working/accident_demo") if Path("/kaggle").exists() else PROJECT_ROOT / "temp" / "accident_demo"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GRADIO_TEMP_DIR", str(WORK_ROOT / "cache"))
import argparse
import json
import shutil
import subprocess
import time
import uuid
import wave
import cv2
import gradio as gr
import numpy as np
import pandas as pd
import yaml
from src.pipeline import AccidentDetectionPipeline, resolve_path


def convert_to_browser_h264(raw_mp4_path, timeout=900):
    """Publish a browser-compatible MP4 only after encoding and decoding succeed."""
    source = Path(raw_mp4_path).resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"Video nguồn chưa được tạo hoặc rỗng: {source}")
    target = source.with_name(f"{source.stem}_h264.mp4")
    temporary = target.with_name(f"{target.stem}.{uuid.uuid4().hex}.tmp.mp4")
    executable = shutil.which("ffmpeg")
    if not executable:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        try:
            result = subprocess.run([
                executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "23",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(temporary)],
                capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Xuất H.264 vượt {timeout} giây. Video gốc vẫn ở {source}. "
                "Chạy lại cell xuất video với timeout lớn hơn hoặc timeout=None."
            ) from exc
        if result.returncode:
            raise RuntimeError("H.264 conversion failed: " + result.stderr.decode(errors="replace")[-2000:])
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("FFmpeg không tạo được video H.264.")
        capture = cv2.VideoCapture(str(temporary))
        try:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("Video H.264 đã xuất nhưng không đọc được frame đầu tiên.")
        finally:
            capture.release()
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)


def _beep(path):
    rate = 22050
    t = np.arange(round(rate * 0.35)) / rate
    samples = (np.sin(2 * np.pi * 880 * t) * 0.15 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(samples.tobytes())
    return str(path)


def analyze_video(video, source, camera, confidence, warning, high, confirmations, duration,
                  cooldown, stride, sound, snapshots, config_path="configs/default.yaml"):
    if warning > high:
        raise gr.Error("Ngưỡng cảnh báo phải nhỏ hơn hoặc bằng ngưỡng mức cao.")
    src = int(camera) if source == "Camera local" else video
    if source == "Camera local" and Path("/kaggle").exists():
        raise gr.Error("Kaggle không truy cập webcam của máy bạn qua chỉ số 0. Hãy tải video lên.")
    if src is None:
        raise gr.Error("Hãy chọn video để phân tích.")
    config = yaml.safe_load(Path(resolve_path(config_path)).read_text(encoding="utf-8"))
    config["detector"]["conf_threshold"] = float(confidence)
    post = config["postprocessing"]
    post.update(warning_thresh=float(warning), high_confidence_thresh=float(high),
        min_consecutive_alerts=int(confirmations), min_duration_seconds=float(duration), cooldown_seconds=float(cooldown))
    # Permit k observations at 0.5-second visual cadence plus the requested dwell.
    interval = config.get("classifiers", {}).get("visual_x3d", {}).get("inference_interval_seconds", 0.5)
    post["window_seconds"] = max(float(post.get("window_seconds", 1.5)), duration + interval, confirmations * interval)
    post["temporal_window"] = max(int(confirmations), post.get("temporal_window", 30))
    pipeline = AccidentDetectionPipeline(config)
    run_dir = WORK_ROOT / uuid.uuid4().hex
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    json_path, csv_path = run_dir / "events.json", run_dir / "events.csv"
    raw_path = run_dir / "annotated.mp4"
    cap, writer = cv2.VideoCapture(src), None
    index, processed, last_display = 0, 0, 0.0
    last_frame = None
    columns = ["event_id", "incident_id", "timestamp_sec", "level", "score", "reasons"]
    table = pd.DataFrame(columns=columns)
    started = time.perf_counter()
    beep = _beep(run_dir / "alert.wav") if sound else None
    try:
        if not cap.isOpened():
            raise gr.Error("Không mở được video/camera.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.0
        pipeline.reset(fps)
        stride = max(1, int(stride))
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, size)
        if not writer.isOpened():
            raise gr.Error("Không tạo được video kết quả.")
        while cap.isOpened():
            if index % stride:
                if not cap.grab():
                    break
                index += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            annotated, alert = pipeline.process_frame(frame, index)
            writer.write(annotated)
            processed += 1
            if pipeline.latest_alerts:
                events = pipeline.post_processor.get_summary()
                json_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
                if snapshots:
                    cv2.imwrite(str(run_dir / f"alert_{index:08d}.jpg"), annotated)
            now = time.perf_counter()
            if now - last_display >= 0.2 or alert:
                scale = min(1.0, 960 / annotated.shape[1])
                display = cv2.resize(annotated, (round(annotated.shape[1] * scale), round(annotated.shape[0] * scale)))
                last_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                table = pd.DataFrame(pipeline.post_processor.get_summary()).reindex(columns=columns)
                state = "Có cảnh báo cần kiểm tra" if pipeline.active_alert_banner and index <= pipeline.banner_display_until_frame else "Chưa có cảnh báo mới"
                mode = "Mô hình video" if pipeline.use_visual else "Baseline quy tắc — chưa đánh giá độ chính xác"
                status = f"{state} | {mode} | {index / fps:.1f}s | {processed / max(now-started, 0.001):.1f} FPS xử lý"
                yield last_frame, table, status, None, None, None, beep if alert and sound else None
                last_display = now
            index += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        events = pipeline.post_processor.get_summary()
        json_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
        pd.DataFrame(events).reindex(columns=columns).to_csv(csv_path, index=False)
    if processed == 0:
        raise gr.Error("Video không có frame đọc được.")
    final_video = convert_to_browser_h264(raw_path)
    table = pd.DataFrame(events).reindex(columns=columns)
    yield last_frame, table, f"Đã xử lý {processed} frame; {len(events)} cảnh báo cần đối chiếu.", final_video, str(json_path), str(csv_path), None


def build_app(config_path="configs/default.yaml"):
    cfg = yaml.safe_load(Path(resolve_path(config_path)).read_text(encoding="utf-8"))
    post = cfg["postprocessing"]
    with gr.Blocks(title="Giám sát sự cố giao thông") as app:
        gr.Markdown("# Giám sát sự cố giao thông\nTải video lên để kiểm tra tai nạn xe máy và các phương tiện. Điểm mô hình cần được hiệu chuẩn trên camera sử dụng.")
        with gr.Row():
            with gr.Column():
                source = gr.Radio(["Video tải lên"] + ([] if Path("/kaggle").exists() else ["Camera local"]), value="Video tải lên", label="Nguồn")
                video = gr.Video(label="Video giao thông", sources=["upload"])
                camera = gr.Number(value=0, precision=0, label="Chỉ số camera local", visible=not Path("/kaggle").exists())
                with gr.Accordion("Điều chỉnh cảnh báo", open=True):
                    warning = gr.Slider(0.1, 0.95, value=post["warning_thresh"], step=0.01, label="Ngưỡng cảnh báo")
                    high = gr.Slider(0.1, 0.99, value=post["high_confidence_thresh"], step=0.01, label="Ngưỡng ưu tiên cao (độ tin cậy, không phải mức thương tích)")
                    confirmations = gr.Slider(1, 8, value=post["min_consecutive_alerts"], step=1, label="Số lần quan sát xác nhận")
                    duration = gr.Slider(0, 3, value=post["min_duration_seconds"], step=0.1, label="Thời gian xác nhận tối thiểu (giây)")
                    cooldown = gr.Slider(0, 30, value=post["cooldown_seconds"], step=1, label="Chống báo lặp cùng sự cố (giây)")
                    sound = gr.Checkbox(False, label="Phát âm báo (trình duyệt có thể cần cho phép âm thanh)")
                    snapshots = gr.Checkbox(True, label="Lưu ảnh tại thời điểm cảnh báo")
                with gr.Accordion("Hiệu năng", open=False):
                    confidence = gr.Slider(0.05, 0.8, value=cfg["detector"]["conf_threshold"], step=0.05, label="Ngưỡng nhận diện phương tiện")
                    stride = gr.Slider(1, 3, value=1, step=1, label="Bước frame; tăng có thể bỏ sót va chạm ngắn")
                start = gr.Button("Phân tích", variant="primary")
                stop = gr.Button("Dừng")
            with gr.Column():
                display = gr.Image(label="Video đang xử lý")
                status = gr.Textbox(label="Trạng thái")
                table = gr.Dataframe(label="Nhật ký cảnh báo")
                result = gr.Video(label="Video kết quả")
                json_file = gr.File(label="Tải nhật ký JSON")
                csv_file = gr.File(label="Tải nhật ký CSV")
                alarm = gr.Audio(label="Âm báo", autoplay=True)
        def run(*args):
            yield from analyze_video(*args, config_path=config_path)
        event = start.click(run, [video, source, camera, confidence, warning, high, confirmations,
            duration, cooldown, stride, sound, snapshots], [display, table, status, result, json_file, csv_file, alarm],
            concurrency_limit=1, concurrency_id="gpu")
        stop.click(fn=None, cancels=[event])
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    args = parser.parse_args()
    build_app(args.config).queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0", share=args.share,
        allowed_paths=[str(WORK_ROOT.resolve())],
    )
