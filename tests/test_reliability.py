"""Regression tests for wrong alerts, leakage, and checkpoint compatibility."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from src.postprocessing.post_processor import PostProcessor
from src.training.data import read_manifest, read_clip
from src.training.evaluation import match_events, event_metrics, calibrate_alerts
from src.features.motion_features import MotionFeatureExtractor
from src.classifiers.lstm_classifier import TrajectoryAccidentClassifier
from src.classifiers.video_classifier import VideoAccidentClassifier


def candidate(track=1, x=0, score=0.8):
    return dict(tracks=[track], bbox=[x, 0, x + 20, 20], score=score, reasons="test")


def test_independent_incidents_do_not_confirm_or_suppress_each_other():
    pp = PostProcessor(min_consecutive_alerts=2, temporal_window=5, fps=10)
    assert pp.process_frame_candidate(0, candidate(1, 0)) is None
    assert pp.process_frame_candidate(1, candidate(2, 200)) is None
    assert pp.process_frame_candidate(2, candidate(1, 0))["tracks"] == [1]
    assert pp.process_frame_candidate(3, candidate(2, 200))["tracks"] == [2]
    assert len(pp.get_summary()) == 2


def test_warning_upgrade_creates_immutable_critical_alert_for_same_incident():
    pp = PostProcessor(min_consecutive_alerts=2, window_seconds=2, fps=10,
                       high_confidence_thresh=0.9)
    assert pp.process_frame_candidate(0, candidate(score=0.7)) is None
    warning = pp.process_frame_candidate(1, candidate(score=0.8))
    assert warning["level"] == "WARNING"
    critical = pp.process_frame_candidate(2, candidate(score=0.95))
    assert critical["level"] == "CRITICAL"
    assert critical["incident_id"] == warning["incident_id"]
    assert critical["event_id"] != warning["event_id"]
    assert critical["timestamp_sec"] == 0.2
    assert pp.process_frame_candidate(3, candidate(score=0.99)) is None
    assert pp.process_frame_candidate(4, candidate(score=0.7)) is None
    history = pp.get_summary()
    assert len(history) == 2
    assert history[0]["level"] == "WARNING" and history[0]["score"] == 0.8
    assert history[0]["timestamp_sec"] == 0.1
    assert history[1]["level"] == "CRITICAL" and history[1]["score"] == 0.95


def test_same_frame_candidates_emit_only_highest_severity():
    pp = PostProcessor(min_consecutive_alerts=1, high_confidence_thresh=0.9)
    alerts = pp.process_frame_candidates(0, [candidate(score=0.7), candidate(score=0.95)])
    assert len(alerts) == 1
    assert alerts[0]["level"] == "CRITICAL"
    assert len(pp.get_summary()) == 1


def test_same_frame_duplicates_are_not_temporal_evidence():
    pp = PostProcessor(min_consecutive_alerts=2)
    assert pp.process_frame_candidates(0, [candidate(), candidate()]) == []


def test_stale_candidates_do_not_confirm_after_gap():
    pp = PostProcessor(min_consecutive_alerts=2, window_seconds=0.5, fps=10)
    pp.process_frame_candidate(0, candidate())
    assert pp.process_frame_candidate(10, candidate()) is None


def test_dwell_and_timestamp_follow_video_fps():
    pp = PostProcessor(min_consecutive_alerts=2, window_seconds=2, min_duration_seconds=0.5)
    pp.set_fps(10)
    pp.process_frame_candidate(0, candidate())
    assert pp.process_frame_candidate(2, candidate()) is None
    event = pp.process_frame_candidate(5, candidate())
    assert event["timestamp_sec"] == 0.5


def test_crowd_does_not_raise_confidence_level():
    pp = PostProcessor(min_consecutive_alerts=1, high_confidence_thresh=0.9)
    event = candidate(score=0.6)
    event["tracks"] = [1, 2, 3, 4]
    assert pp.process_frame_candidate(0, event)["level"] == "WARNING"


def test_event_matching_is_bounded_and_one_to_one():
    truth = [{"start_sec": 10, "end_sec": 12}]
    predictions = [{"timestamp_sec": t} for t in (11, 11.5, 90)]
    pairs, fp, fn = match_events(predictions, truth)
    assert len(pairs) == 1 and fp == 2 and fn == 0
    assert match_events([{"timestamp_sec": 90}], truth) == ([], 1, 1)


def test_far_uses_normal_video_hours():
    result = event_metrics([
        {"events": [], "predictions": [{"timestamp_sec": 1}], "duration_sec": 3600},
        {"events": [{"start_sec": 10, "end_sec": 12, "vehicle_types": ["motorcycle"]}],
         "predictions": [], "duration_sec": 3600}])
    assert result["false_alerts_per_hour_normal"] == 1
    assert result["false_alerts_per_hour_all"] == 0.5
    assert result["recall_by_vehicle"]["motorcycle"]["recall"] == 0
    assert result["latency_median_sec"] is None


def test_metrics_count_upgrade_once_but_keep_both_log_rows():
    predictions = [
        {"timestamp_sec": 10.5, "incident_id": 1, "level": "WARNING"},
        {"timestamp_sec": 11.0, "incident_id": 1, "level": "CRITICAL"},
    ]
    result = event_metrics([{"events": [{"start_sec": 10, "end_sec": 12}],
                             "predictions": predictions, "duration_sec": 60}])
    assert result["tp"] == 1 and result["fp"] == 0
    assert len(predictions) == 2


def test_manifest_rejects_source_leakage_and_lfs_pointer(tmp_path):
    rows = [dict(clip_id=str(i), video_path=f"{i}.mp4", source_id="same", split=s,
                 label=i, start_sec=0, end_sec=4) for i, s in enumerate(["train", "val"])]
    p = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    with pytest.raises(ValueError, match="leakage"):
        read_manifest(p, check_files=False)
    rows[1]["source_id"] = "other"
    pd.DataFrame(rows).to_csv(p, index=False)
    (tmp_path / "0.mp4").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="LFS"):
        read_manifest(p)


def test_time_normalized_motion_handles_skipped_frames():
    extractor = MotionFeatureExtractor(smoothing_window=1)
    centers = np.array([[0,0],[10,0],[20,0]], dtype=np.float32)
    boxes = np.tile([0,0,10,10], (3,1))
    full = extractor.compute_single_track_features(centers, boxes, [0,1,2])
    skipped = extractor.compute_single_track_features(centers * 2, boxes, [0,2,4])
    np.testing.assert_allclose(full["velocity"], skipped["velocity"])


def test_partial_lstm_checkpoint_is_rejected(tmp_path):
    model = TrajectoryAccidentClassifier()
    state = model.state_dict()
    del state["fc.3.weight"]
    path = tmp_path / "incomplete.pt"
    torch.save({"model_state_dict": state}, path)
    with pytest.raises(RuntimeError):
        TrajectoryAccidentClassifier.load_from_checkpoint(path)


def test_visual_missing_weights_never_runs_random_model():
    with pytest.raises(FileNotFoundError):
        VideoAccidentClassifier("missing_visual_weights.pt", device="cpu")


def test_calibration_rejects_test_partition():
    with pytest.raises(ValueError, match="validation"):
        calibrate_alerts([{"split": "test"}], {})


def test_yolo_audit_preserves_input_and_rejects_duplicate_images(tmp_path):
    import yaml
    from src.training.yolo_data import audit_yolo_dataset
    rows = []
    for split, color in [("train", 10), ("val", 220)]:
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        image = tmp_path / "images" / split / "frame.jpg"
        cv2.imwrite(str(image), np.full((16,16,3), color, np.uint8))
        (tmp_path / "labels" / split / "frame.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        rows.append(dict(image_path=f"images/{split}/frame.jpg", source_id=split, split=split))
    groups = tmp_path / "groups.csv"
    pd.DataFrame(rows).to_csv(groups, index=False)
    source = tmp_path / "data.yaml"
    source.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": ["motorcycle"]}))
    before = source.read_bytes()
    normalized, report = audit_yolo_dataset(source, tmp_path / "working/data.yaml", groups)
    assert normalized.is_file() and source.read_bytes() == before
    assert report["boxes_per_class"]["val"] == [1]
    (tmp_path / "images/val/frame.jpg").write_bytes((tmp_path / "images/train/frame.jpg").read_bytes())
    with pytest.raises(ValueError, match="Identical images"):
        audit_yolo_dataset(source, tmp_path / "working/data.yaml", groups)


def test_video_decode_preserves_temporal_order(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32,32))
    assert writer.isOpened()
    for value in range(0, 100, 10):
        writer.write(np.full((32,32,3), value, np.uint8))
    writer.release()
    frames = read_clip(path, 0, 1, num_frames=5)
    means = [f.mean() for f in frames]
    assert len(frames) == 5 and means == sorted(means) and means[-1] > means[0] + 70


def test_visual_branch_runs_without_vehicle_pairs_and_counts_only_fresh_scores(monkeypatch):
    import src.pipeline as module
    from types import SimpleNamespace

    class Detector:
        def __init__(self, **kwargs):
            self.model = SimpleNamespace(names={0: "car"})
        def class_name(self, index):
            return "car"
        def reset(self):
            pass
        def track(self, frame, persist=True):
            return dict(track_ids=np.array([], int), bboxes=np.empty((0,4)),
                        classes=np.array([], int), confs=np.array([]))

    class Visual:
        num_frames, crop_size, clip_seconds = 13, 32, 4.0
        def __init__(self, *args, **kwargs):
            self.calls = 0
        def predict(self, frames):
            self.calls += 1
            assert len(frames) == 13
            return 0.95

    monkeypatch.setattr(module, "YOLODetector", Detector)
    monkeypatch.setattr(module, "VideoAccidentClassifier", Visual)
    config = {"system": {"device": "cpu", "fps": 30},
              "classifiers": {"visual_x3d": {"enabled": True, "weights": "fixture.pt"},
                              "rule_based": {"allow_motion_only": False}},
              "postprocessing": {"window_seconds": 2, "min_consecutive_alerts": 3}}
    pipeline = module.AccidentDetectionPipeline(config)
    for index in range(120):
        pipeline.process_frame(np.zeros((32,32,3), np.uint8), index)
    assert pipeline.visual_classifier.calls == 1  # 4-second clips must produce a score
    assert pipeline.post_processor.get_summary() == []  # not 13 cached copies of the score
    for index in range(120, 150):
        pipeline.process_frame(np.zeros((32,32,3), np.uint8), index)
    assert len(pipeline.post_processor.get_summary()) == 1
    pipeline.reset(25)
    assert not pipeline.frame_buffer and not pipeline.post_processor.get_summary()
    assert pipeline.post_processor.fps == 25


def test_collect_validation_handles_early_eof_without_raising_truncated(tmp_path, monkeypatch):
    from scripts.collect_validation import collect_validation
    import src.pipeline as module
    from types import SimpleNamespace

    class DummyDetector:
        def __init__(self, **kwargs):
            self.model = SimpleNamespace(names={0: "car"})
        def class_name(self, index): return "car"
        def reset(self): pass
        def track(self, frame, persist=True):
            return dict(track_ids=np.array([], int), bboxes=np.empty((0,4)),
                        classes=np.array([], int), confs=np.array([]))

    monkeypatch.setattr(module, "YOLODetector", DummyDetector)

    # Create a dummy video with 15 frames
    video_file = tmp_path / "test_normal.avi"
    writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 32))
    for _ in range(15):
        writer.write(np.zeros((32, 32, 3), np.uint8))
    writer.release()

    manifest = tmp_path / "events.json"
    manifest.write_text(json.dumps([
        {"video_file": str(video_file), "source_id": "test_normal", "split": "val", "events": []}
    ]))

    cfg = {"system": {"device": "cpu", "fps": 10},
           "classifiers": {"visual_x3d": {"enabled": False}, "rule_based": {"allow_motion_only": False}},
           "postprocessing": {"window_seconds": 2, "min_consecutive_alerts": 2}}

    out = tmp_path / "out.json"
    records = collect_validation(manifest, tmp_path, cfg, out)
    assert len(records) == 1
    assert records[0]["duration_sec"] == 1.5
    assert out.is_file()

