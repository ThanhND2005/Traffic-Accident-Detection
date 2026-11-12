"""Record fresh inference observations for event-level validation/calibration."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from src.pipeline import AccidentDetectionPipeline


def collect_validation(manifest, video_dir, config, output):
    items = json.loads(Path(manifest).read_text(encoding="utf-8"))
    selected = [i for i in items if i.get("split") == "val"]
    if not selected:
        raise ValueError("No explicitly marked validation recordings")
    for key in ("source_id", "video_file"):
        groups = {}
        for item in items:
            if key not in item:
                raise ValueError(f"Event manifest requires {key}")
            groups.setdefault(item[key], set()).add(item.get("split"))
        if any(len(s) > 1 for s in groups.values()):
            raise ValueError(f"Source leakage: {key}")
    pipeline = AccidentDetectionPipeline(config)
    records = []
    for item in selected:
        video_path = Path(video_dir) / item["video_file"]
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {item['video_file']}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Cannot decode {item['video_file']}: invalid FPS")
            pipeline.reset(fps)
            observations = []
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pipeline.process_frame(frame, index)
                if pipeline.latest_candidates:
                    observations.append({"frame_id": index, "candidates": pipeline.latest_candidates})
                index += 1
            if index == 0:
                raise ValueError(f"Cannot decode {item['video_file']}: no decodable frames")
            actual_duration = index / fps
            for event in item.get("events", []):
                if not (0 <= event["start_sec"] <= event["end_sec"] <= actual_duration + 0.15):
                    raise ValueError(
                        f"Event timestamps [{event['start_sec']}, {event['end_sec']}] "
                        f"exceed decodable video duration {actual_duration:.2f}s in {item['video_file']}"
                    )
            records.append({**item, "fps": fps, "duration_sec": actual_duration, "observations": observations})
        finally:
            cap.release()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    target.with_suffix(".config.json").write_text(json.dumps(pipeline.config, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/validation_observations.json")
    args = parser.parse_args()
    collect_validation(args.manifest, args.video_dir, args.config, args.output)
