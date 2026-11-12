"""
Unit & Integration Tests for AccidentDetectionPipeline.
"""

import numpy as np
import pytest
from src.pipeline import AccidentDetectionPipeline


def test_pipeline_initialization():
    pipeline = AccidentDetectionPipeline("configs/default.yaml")
    assert pipeline is not None
    assert pipeline.detector is not None
    assert pipeline.trajectory_manager is not None
    assert pipeline.feature_extractor is not None
    assert pipeline.rule_detector is not None
    assert pipeline.post_processor is not None


def test_pipeline_process_frame():
    pipeline = AccidentDetectionPipeline("configs/default.yaml")
    synthetic_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    annotated, alert = pipeline.process_frame(synthetic_frame, frame_idx=0)
    assert annotated.shape == synthetic_frame.shape
    # No accident on a black frame
    assert alert is None


def test_pipeline_simulated_collision():
    pipeline = AccidentDetectionPipeline("configs/default.yaml")

    # Manually inject two tracks approaching each other violently to trigger rule detector
    tids = np.array([1, 2], dtype=np.int32)
    classes = np.array([3, 3], dtype=np.int32)
    confs = np.array([0.9, 0.9], dtype=np.float32)

    # Enough history for min_track_length=10 and the 5-frame smoothing window.
    # Approach for ten frames, then overlap and stop for five frames.
    for f in range(15):
        if f < 10:
            # Vehicle 1 moving right
            b1 = np.array([100 + f * 10, 200, 140 + f * 10, 240], dtype=np.float32)
            # Vehicle 2 moving left
            b2 = np.array([300 - f * 10, 200, 340 - f * 10, 240], dtype=np.float32)
        else:
            # Collision: sudden high overlap and stopped
            b1 = np.array([190, 200, 230, 240], dtype=np.float32)
            b2 = np.array([195, 200, 235, 240], dtype=np.float32)

        bboxes = np.stack([b1, b2], axis=0)
        pipeline.trajectory_manager.update(f, tids, bboxes, classes, confs)

    # Check that rule detector flags collision
    c_a = pipeline.trajectory_manager.get_trajectory(1)
    b_a = pipeline.trajectory_manager.get_bboxes(1)
    c_b = pipeline.trajectory_manager.get_trajectory(2)
    b_b = pipeline.trajectory_manager.get_bboxes(2)

    f_a = pipeline.feature_extractor.compute_single_track_features(c_a, b_a)
    f_b = pipeline.feature_extractor.compute_single_track_features(c_b, b_b)

    eval_res = pipeline.rule_detector.evaluate_pairwise(1, 2, f_a, f_b, b_a, b_b, current_frame=14)
    assert eval_res is not None
    assert eval_res["score"] >= 0.5


def test_confirmed_incident_box_stays_visible_when_scene_score_is_higher(monkeypatch):
    import src.pipeline as module
    from types import SimpleNamespace

    class Detector:
        def __init__(self, weights="yolo11s.pt", **kwargs):
            self.incident = str(weights).endswith("incident.pt")
            self.model = SimpleNamespace(names={0: "accident" if self.incident else "car"})
            self.calls = 0

        def class_name(self, index):
            return self.model.names[int(index)]

        def reset(self):
            pass

        def track(self, frame, persist=True):
            return dict(track_ids=np.array([], dtype=int), bboxes=np.empty((0, 4)),
                        classes=np.array([], dtype=int), confs=np.array([]))

        def detect(self, frame):
            self.calls += 1
            boxes = [[30, 70, 80, 120]] if self.calls <= 3 else []
            score = 0.95 if self.calls == 3 else 0.8
            return dict(bboxes=np.asarray(boxes, dtype=float).reshape(-1, 4),
                        classes=np.zeros(len(boxes), dtype=int), confs=np.full(len(boxes), score))

    class Visual:
        num_frames, crop_size, clip_seconds = 2, 32, 0.2

        def __init__(self, *args, **kwargs):
            pass

        def predict(self, frames):
            return 0.99

    monkeypatch.setattr(module, "YOLODetector", Detector)
    monkeypatch.setattr(module, "VideoAccidentClassifier", Visual)
    pipeline = module.AccidentDetectionPipeline({
        "system": {"device": "cpu", "fps": 10},
        "incident_detector": {"enabled": True, "weights": "incident.pt", "every_n_frames": 1},
        "classifiers": {"rule_based": {"enabled": False},
                        "visual_x3d": {"enabled": True, "weights": "visual.pt",
                                       "inference_interval_seconds": 1}},
        "postprocessing": {"min_consecutive_alerts": 2, "window_seconds": 2,
                           "high_confidence_thresh": 0.9},
        "alerts": {"banner_seconds": 1},
    })
    frame = np.zeros((180, 180, 3), dtype=np.uint8)
    before, _ = pipeline.process_frame(frame, 0)
    confirmed, _ = pipeline.process_frame(frame, 1)
    held, _ = pipeline.process_frame(frame, 2)
    history = [dict(event) for event in pipeline.post_processor.get_summary()]
    expired, _ = pipeline.process_frame(frame, 13)

    assert tuple(before[70, 30]) != (0, 0, 255)
    assert tuple(confirmed[70, 30]) == (0, 0, 255)
    assert tuple(held[70, 30]) == (0, 0, 255)
    assert tuple(expired[70, 30]) != (0, 0, 255)
    assert [(event["level"], event["incident_id"]) for event in history] == [
        ("WARNING", 1), ("CRITICAL", 1)]
    assert tuple(confirmed[10, 10]) == (0, 140, 255)  # WARNING banner
    assert tuple(held[10, 10]) == (0, 0, 200)  # New CRITICAL alert on top
    assert tuple(held[58, 10]) == (0, 140, 255)  # Previous WARNING still visible
