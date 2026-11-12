"""Evaluate continuous videos; every ground-truth incident must have bounded timestamps."""
import argparse
import json
import time
from pathlib import Path
import cv2
from src.pipeline import AccidentDetectionPipeline
from src.training.evaluation import event_metrics


def evaluate_system(manifest_path, video_dir, config_path="configs/default.yaml", temporal_tolerance_sec=2.0,
                    split="test", output="results/evaluation.json", max_delay=5.0):
    items = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not items or any("split" not in item for item in items):
        raise ValueError("Each event-manifest item needs explicit split, video_file and events")
    selected = [item for item in items if item["split"] == split]
    if not selected:
        raise ValueError(f"No {split} videos")
    groups = {}
    for item in items:
        source = item.get("source_id", item["video_file"])
        groups.setdefault(source, set()).add(item["split"])
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError("Source leakage in event manifest")
    pipeline = AccidentDetectionPipeline(config_path)
    records, processed = [], 0
    started = time.perf_counter()
    for item in selected:
        path = Path(video_dir) / item["video_file"]
        cap = cv2.VideoCapture(str(path))
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps <= 0 or count <= 0:
            raise ValueError(f"Cannot decode {path}; evaluation must not silently skip videos")
        if "events" not in item:
            raise ValueError("Use events: [] for normal videos, timestamps for every accident")
        for event in item["events"]:
            if not 0 <= event["start_sec"] <= event["end_sec"] <= count / fps:
                raise ValueError(f"Invalid event timestamps: {path}")
        record = {**item, "duration_sec": count / fps, "fps": fps}
        record["predictions"] = pipeline.process_video(str(path))  # resets tracker and alerts per video
        records.append(record)
        processed += count
    metrics = event_metrics(records, temporal_tolerance_sec, max_delay)
    metrics["processed_fps"] = processed / max(time.perf_counter() - started, 1e-6)
    result = {"split": split, "metrics": metrics, "records": records, "config": pipeline.config}
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=["val","test"], default="test")
    parser.add_argument("--output", default="results/evaluation.json")
    args = parser.parse_args()
    evaluate_system(args.manifest, args.video_dir, args.config, split=args.split, output=args.output)
