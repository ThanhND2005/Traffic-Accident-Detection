"""Extract the exact runtime motion features with explicit pair annotations."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from .data import read_manifest
from ..pipeline import AccidentDetectionPipeline
from ..features.motion_features import FEATURE_SCHEMA


def extract_motion_features(manifest, config, output, pairs_csv=None, data_root=None, preview_dir=None):
    frame = read_manifest(manifest, data_root)
    # No reading test videos during feature extraction for fitting.
    frame = frame[frame.split.isin(["train", "val"])]
    pairs = pd.read_csv(pairs_csv, dtype={"clip_id": str}) if pairs_csv else pd.DataFrame()
    required = {"clip_id", "track_a", "track_b", "start_sec", "end_sec"}
    if not pairs.empty and not required.issubset(pairs):
        raise ValueError(f"Pair annotations require {sorted(required)}")
    pipeline = AccidentDetectionPipeline(config)
    if pipeline.use_visual or pipeline.lstm_classifier is not None:
        raise ValueError("Feature extraction must use rules/vehicle detector only")
    xs, ys, sources, splits, ids = [], [], [], [], []
    for row in frame.itertuples():
        annotations = pairs[pairs.clip_id == row.clip_id] if not pairs.empty else pairs
        if row.label == 1 and annotations.empty and preview_dir is None:
            raise ValueError(f"Accident clip needs annotated participant track IDs: {row.clip_id}")
        cap = cv2.VideoCapture(row.resolved_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        pipeline.reset(fps)
        first, last = round(row.start_sec * fps), round(row.end_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        writer = None
        try:
            if preview_dir:
                directory = Path(preview_dir)
                directory.mkdir(parents=True, exist_ok=True)
                name = row.clip_id.replace("/", "_").replace("\\", "_")
                writer = cv2.VideoWriter(str(directory / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                    (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
                if not writer.isOpened():
                    raise RuntimeError("Cannot write tracking preview")
            for i in range(first, last):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Video truncated: {row.resolved_path}")
                annotated, _ = pipeline.process_frame(image, i - first)
                if writer:
                    writer.write(annotated)
                if (i - first) % max(1, round(fps * 0.5)):
                    continue
                manager = pipeline.trajectory_manager
                for a, b in manager.get_interacting_pairs(i - first, distance_threshold=image.shape[1] * 0.15):
                    target = 0
                    if row.label == 1:
                        matching = [e for e in annotations.itertuples()
                                    if {a, b} == {int(e.track_a), int(e.track_b)}
                                    and e.start_sec <= i / fps <= e.end_sec]
                        if not matching:
                            continue  # unknown pairs in a positive clip are not automatic negatives
                        target = 1
                    sequence = pipeline.feature_extractor.compute_pairwise_sequence(manager.tracks[a], manager.tracks[b])
                    if sequence is None:
                        continue
                    xs.append(sequence); ys.append(target); sources.append(row.source_id); splits.append(row.split)
                    ids.append(f"{row.clip_id}:{i}:{a}:{b}")
        finally:
            cap.release()
            if writer:
                writer.release()
    if preview_dir and not pairs_csv:
        print("Tracking previews saved. Annotate pairs, then rerun extraction with pairs_csv.")
        return None
    if not xs or len(set(ys)) < 2:
        raise ValueError("No valid positive/negative pairs; LSTM is optional, use the video branch first")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=np.asarray(xs, np.float32), y=np.asarray(ys, np.int64),
        source_id=np.asarray(sources), split=np.asarray(splits), sample_id=np.asarray(ids), feature_schema=FEATURE_SCHEMA)
    output.with_suffix(".json").write_text(json.dumps(pipeline.config, indent=2), encoding="utf-8")
    return output
