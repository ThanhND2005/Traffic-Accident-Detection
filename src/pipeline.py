"""Vehicle tracking, periodic scene classification and per-incident alerts."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import logging
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
import yaml
from .detection.yolo_detector import YOLODetector
from .tracking.trajectory_manager import TrajectoryManager
from .features.motion_features import MotionFeatureExtractor, FEATURE_SCHEMA
from .classifiers.rule_based import RuleBasedAccidentDetector
from .classifiers.lstm_classifier import TrajectoryAccidentClassifier
from .classifiers.video_classifier import VideoAccidentClassifier, resize_frame
from .fusion.fusion import AccidentFusion
from .postprocessing.post_processor import PostProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    p = Path(value)
    if p.is_absolute() or p.is_file():
        return str(p)
    return str(PROJECT_ROOT / p)


class AccidentDetectionPipeline:
    def __init__(self, config_path_or_dict="configs/default.yaml"):
        if isinstance(config_path_or_dict, (str, Path)):
            self.config = yaml.safe_load(Path(resolve_path(config_path_or_dict)).read_text(encoding="utf-8"))
        else:
            self.config = deepcopy(config_path_or_dict)
        self.logger = logging.getLogger(__name__)
        system = self.config.get("system", {})
        self.device = system.get("device", "auto")
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if str(self.device).startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.fps = float(system.get("fps", 30))
        self.meter_per_pixel = system.get("meter_per_pixel")
        det = self.config.get("detector", {})
        weights = det.get("weights", "yolo11s.pt")
        if "/" in weights or "\\" in weights or (PROJECT_ROOT / weights).is_file():
            weights = resolve_path(weights)
        self.detector = YOLODetector(
            weights=weights, device=self.device, conf_threshold=det.get("conf_threshold", 0.1),
            iou_threshold=det.get("iou_threshold", 0.6), target_classes=det.get("classes", [0,1,2,3,5,7]),
            tracker_config=resolve_path(self.config.get("tracker", {}).get("config_path", "configs/bytetrack_custom.yaml")),
            img_size=det.get("img_size", 640), half=det.get("half", True),
            target_class_names=det.get("class_names"))
        model_names = self.detector.model.names
        names = {str(n).lower() for n in (model_names.values() if isinstance(model_names, dict) else model_names)}
        if not names & {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}:
            raise ValueError("Vehicle detector lacks named vehicle classes. Do not use an accident-only detector for tracking.")
        features = self.config.get("features", {})
        self.trajectory_manager = TrajectoryManager(features.get("max_history", 90))
        self.feature_extractor = MotionFeatureExtractor(smoothing_window=features.get("smoothing_window", 5))
        classifiers = self.config.get("classifiers", {})
        rules = dict(classifiers.get("rule_based", {}))
        self.use_rules = rules.pop("enabled", True)
        self.allow_motion_only = rules.pop("allow_motion_only", True)
        rules["min_track_length"] = features.get("min_track_length", 10)
        self.rule_detector = RuleBasedAccidentDetector(**rules)
        self.lstm_classifier = None
        lstm = classifiers.get("lstm", {})
        if lstm.get("enabled", False):
            self.lstm_classifier = TrajectoryAccidentClassifier.load_from_checkpoint(resolve_path(lstm["weights"]), self.device)
            if self.lstm_classifier.feature_schema != FEATURE_SCHEMA:
                raise ValueError("LSTM feature schema mismatch: retrain using notebook 05")
        vis = classifiers.get("visual_x3d", {})
        self.use_visual = vis.get("enabled", False)
        self.visual_classifier = VideoAccidentClassifier(resolve_path(vis["weights"]), device=self.device) if self.use_visual else None
        self.visual_interval = float(vis.get("inference_interval_seconds", 0.5))
        if self.visual_interval <= 0:
            raise ValueError("visual inference interval must be positive")
        self.clip_seconds = self.visual_classifier.clip_seconds if self.use_visual else 4.0
        self.visual_samples = self.visual_classifier.num_frames if self.use_visual else 13
        self.fusion_enabled = self.config.get("fusion", {}).get("enabled", False)
        fus = self.config.get("fusion", {})
        self.fusion = AccidentFusion(method=fus.get("method", "weighted"),
            motion_weight=fus.get("motion_weight", 0.3), visual_weight=fus.get("visual_weight", 0.7),
            weights_path=resolve_path(fus["weights"]) if self.fusion_enabled and fus.get("weights") else None,
            device=self.device)
        incident = self.config.get("incident_detector", {})
        self.incident_detector = None
        self.incident_names = set(incident.get("class_names", ["accident", "collision", "fallen_bike"]))
        self.incident_class_ids = incident.get("class_ids")
        self.incident_interval = max(1, int(incident.get("every_n_frames", 3)))
        if incident.get("enabled", False):
            self.incident_detector = YOLODetector(weights=resolve_path(incident["weights"]), device=self.device,
                conf_threshold=incident.get("conf_threshold", 0.5), img_size=det.get("img_size", 640))
            available = {self.incident_detector.class_name(i) for i in self.incident_detector.model.names}
            if not available & self.incident_names and not self.incident_class_ids:
                raise ValueError("Incident class mapping missing; verify dataset names or explicit class_ids")
        self.post_processor = PostProcessor(fps=self.fps, **self.config.get("postprocessing", {}))
        self.reset()

    def reset(self, fps=None):
        if fps is not None:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid video FPS")
            self.fps = float(fps)
        self.post_processor.set_fps(self.fps)
        self.post_processor.reset()
        self.detector.reset()
        self.trajectory_manager.tracks.clear()
        self.trajectory_manager.last_seen.clear()
        self.feature_extractor.fps = self.fps
        self.frame_buffer = deque(maxlen=self.visual_samples + 2)
        self.next_visual_sample = 0.0
        self.next_visual_eval = 0.0
        self.active_alert_banner = None
        self.banner_display_until_frame = 0
        self.visible_alerts = deque()
        self._last_time = None
        self.current_fps = 0.0
        self.latest_scores = None
        self.latest_alerts = []
        self.latest_candidates = []
        self.motion_observations = deque()

    def process_frame(self, frame, frame_idx):
        timestamp = frame_idx / self.fps
        self.feature_extractor.set_frame_shape(frame.shape[:2])
        if self.use_visual and timestamp + 1e-6 >= self.next_visual_sample:
            self.frame_buffer.append((timestamp, resize_frame(frame, self.visual_classifier.crop_size)))
            sample_interval = max(1 / self.fps, self.clip_seconds - 1 / self.fps) / (self.visual_samples - 1)
            while self.next_visual_sample <= timestamp + 1e-6:
                self.next_visual_sample += sample_interval
        result = self.detector.track(frame, persist=True)
        track_ids, bboxes, classes, confs = (result[k] for k in ("track_ids", "bboxes", "classes", "confs"))
        manager = self.trajectory_manager
        manager.update(frame_idx, track_ids, bboxes, classes, confs)
        manager.cleanup_old_tracks(frame_idx, max_age=round(self.fps * 2))
        feature_cache = {}
        motion_candidates = []
        for tid in track_ids:
            if tid < 0:
                continue
            feature_cache[int(tid)] = self.feature_extractor.compute_single_track_features(
                manager.get_trajectory(tid), manager.get_bboxes(tid), manager.get_frame_ids(tid))
            if self.use_rules and len(manager.tracks[tid]) >= self.config.get("features", {}).get("min_track_length", 10):
                single = self.rule_detector.detect_single(int(tid), feature_cache[int(tid)], manager.get_bboxes(tid)[-1], frame_idx)
                if single:
                    motion_candidates.append(single)
        for a, b in manager.get_interacting_pairs(frame_idx, distance_threshold=frame.shape[1] * 0.15):
            if a not in feature_cache or b not in feature_cache:
                continue
            event = self.rule_detector.evaluate_pairwise(a, b, feature_cache[a], feature_cache[b],
                manager.get_bboxes(a), manager.get_bboxes(b), frame_idx) if self.use_rules else None
            if self.lstm_classifier is not None:
                sequence = self.feature_extractor.compute_pairwise_sequence(manager.tracks[a], manager.tracks[b], self.lstm_classifier.seq_len)
                if sequence is not None:
                    score = self.lstm_classifier.predict_proba(sequence, self.device)
                    if event is None:
                        ba, bb = manager.get_bboxes(a)[-1], manager.get_bboxes(b)[-1]
                        event = {"tracks": [int(a), int(b)], "bbox": [float(min(ba[0],bb[0])), float(min(ba[1],bb[1])), float(max(ba[2],bb[2])), float(max(ba[3],bb[3]))], "reasons": "trajectory_model"}
                    event["score"] = score
            if event:
                motion_candidates.append(event)
        motion_score = max((c["score"] for c in motion_candidates), default=0.0)
        self.motion_observations.append((timestamp, motion_score))
        while self.motion_observations and self.motion_observations[0][0] < timestamp - self.clip_seconds:
            self.motion_observations.popleft()
        window_motion = max((s for _, s in self.motion_observations), default=0.0)
        candidates = motion_candidates if self.allow_motion_only else []
        self.latest_scores = None
        if self.use_visual and len(self.frame_buffer) >= self.visual_samples and timestamp >= self.next_visual_eval:
            # Fresh model evaluations are evidence; cached scores aren't counted repeatedly.
            frames = [f for _, f in list(self.frame_buffer)[-self.visual_samples:]]
            visual_score = self.visual_classifier.predict(frames)
            self.next_visual_eval = timestamp + self.visual_interval
            score = self.fusion.fuse(window_motion, visual_score) if self.fusion_enabled else visual_score
            self.latest_scores = {"timestamp_sec": timestamp, "motion_score": window_motion, "visual_score": visual_score}
            candidates.append({"frame_id": frame_idx, "tracks": [], "bbox": [], "scope": "scene",
                               "score": score, "motion_score": window_motion, "visual_score": visual_score,
                               "reasons": "video_scene"})
        if self.incident_detector is not None and frame_idx % self.incident_interval == 0:
            incidents = self.incident_detector.detect(frame)
            for box, cls, score in zip(incidents["bboxes"], incidents["classes"], incidents["confs"]):
                name = self.incident_detector.class_name(cls)
                if name in self.incident_names or (self.incident_class_ids and int(cls) in self.incident_class_ids):
                    candidates.append({"frame_id": frame_idx, "tracks": [], "bbox": box.tolist(),
                                       "score": float(score), "reasons": "incident_detector:" + name})
        self.latest_candidates = deepcopy(candidates)
        self.latest_alerts = self.post_processor.process_frame_candidates(frame_idx, candidates)
        alert = max(self.latest_alerts, key=lambda item: (item["level"] == "CRITICAL", item["score"])) if self.latest_alerts else None
        banner_frames = max(0, round(self.fps * self.config.get("alerts", {}).get("banner_seconds", 3)))
        for new_alert in self.latest_alerts:
            self.visible_alerts.append((frame_idx + banner_frames, deepcopy(new_alert)))
        while self.visible_alerts and self.visible_alerts[0][0] < frame_idx:
            self.visible_alerts.popleft()
        if alert:
            self.active_alert_banner = deepcopy(alert)
            self.banner_display_until_frame = frame_idx + banner_frames
        now = time.perf_counter()
        if self._last_time is not None:
            self.current_fps = 1.0 / max(now - self._last_time, 1e-6)
        self._last_time = now
        box_lifetime = banner_frames
        active_incidents = [
            event for event in self.post_processor.active_incidents
            if frame_idx - event["frame_end"] <= box_lifetime and len(event.get("bbox", [])) == 4
        ]
        annotated = self._render_visualizations(frame.copy(), frame_idx, track_ids, bboxes, active_incidents, classes)
        return annotated, alert

    def _render_visualizations(
        self,
        frame: np.ndarray,
        frame_idx: int,
        track_ids: np.ndarray,
        bboxes: np.ndarray,
        active_incidents: List[Dict[str, Any]],
        classes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render trajectories, bounding boxes, vehicle speed, and alert banners onto the frame."""
        h, w = frame.shape[:2]

        coco_labels = {
            0: "Person",
            1: "Bicycle",
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck",
        }

        # Draw vehicle tracks and real-time speeds
        for i, tid in enumerate(track_ids):
            if tid < 0:
                continue
            box = bboxes[i].astype(int)
            cls_id = int(classes[i]) if (classes is not None and i < len(classes)) else -1
            if hasattr(self.detector, 'model') and self.detector.model and hasattr(self.detector.model, 'names'):
                cls_name = self.detector.class_name(cls_id)
            else:
                cls_name = coco_labels.get(cls_id, "Vehicle")

            # Real-time speed calculation from trajectory manager
            speeds = self.trajectory_manager.get_speed(tid)
            if speeds is not None and len(speeds) > 0:
                recent_speeds = speeds[-5:]
                speed_px = float(np.mean(recent_speeds))
                # km/h = speed (px/frame) * fps * meter_per_pixel * 3.6
                speed_kmh = speed_px * self.fps * (self.meter_per_pixel or 0) * 3.6
            else:
                speed_kmh = 0.0

            # Color coding: Red for confirmed incidents, Amber if > 60 km/h, Green normal
            name_lower = str(cls_name).lower()
            is_incident_track = any(tid in event.get("tracks", []) for event in active_incidents)
            if any(k in name_lower for k in ["accident", "crash", "collision"]):
                color = (0, 0, 255)       # Red for accident
            elif any(k in name_lower for k in ["fallen", "fall"]):
                color = (0, 140, 255)     # Orange for fallen bike
            elif is_incident_track:
                color = (0, 0, 255)
            elif speed_kmh > 60:
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)

            # Draw bounding box
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)

            # Draw Speed & ID Tag
            tag = f"ID:{tid} {cls_name}"
            if self.meter_per_pixel:
                tag += f" | ~{speed_kmh:.0f} km/h"
            (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            y_text = max(18, box[1] - 5)
            cv2.rectangle(
                frame,
                (box[0], y_text - th - bl - 2),
                (box[0] + tw + 4, y_text + 2),
                (30, 30, 30),
                -1,
            )
            cv2.putText(
                frame, tag, (box[0] + 2, y_text - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
            )

            # Draw trajectory path
            traj = self.trajectory_manager.get_trajectory(tid)
            if len(traj) > 1:
                pts = traj[-20:].astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, (255, 200, 0), 2)

        # Keep each alert visible for its own display period, including upgrades.
        for row, (_, banner) in enumerate(reversed(self.visible_alerts)):
            level = banner["level"]
            score = banner["score"]
            bg_color = (0, 0, 200) if level == "CRITICAL" else (0, 140, 255)
            top = row * 48
            if top >= h:
                break
            cv2.rectangle(frame, (0, top), (w, min(h - 1, top + 47)), bg_color, -1)
            banner_text = (f"#{banner['event_id']} incident {banner['incident_id']} "
                           f"[{level}] score {score:.2f} | {banner['reasons']}")
            cv2.putText(
                frame, banner_text, (12, min(h - 8, top + 31)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

        # Draw one red box for each confirmed incident with spatial evidence.
        # Scene-only X3D scores have no location and must not invent a box.
        for event in active_incidents:
            box = np.asarray(event["bbox"], dtype=float)
            if not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            x1, x2 = max(0, x1), min(w - 1, x2)
            y1, y2 = max(0, y1), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"{event['level']} {event['score']:.2f}"
            text_y = y1 - 8 if y1 >= 24 else min(h - 8, y1 + 20)
            cv2.putText(frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 255), 2, cv2.LINE_AA)

        # Real-time HUD watermark (FPS, Frame, Active Tracks)
        ts_sec = frame_idx / max(self.fps, 1.0)
        fps_val = self.current_fps if self.current_fps > 0 else self.fps
        active_cnt = len([t for t in track_ids if t >= 0])
        hud_text = f"Time: {ts_sec:.1f}s | Frame: {frame_idx} | Real-Time: {fps_val:.1f} FPS | Active: {active_cnt}"
        (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (10, h - 30), (20 + hw, h - 6), (20, 20, 20), -1)
        cv2.putText(
            frame, hud_text, (15, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

        return frame

    def process_video(self, video_path, output_path=None, callback=None):
        cap = cv2.VideoCapture(str(video_path))
        writer = None
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.reset(fps if np.isfinite(fps) and fps > 0 else 30)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if output_path:
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create video: {output_path}")
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, alert = self.process_frame(frame, index)
                if writer is not None:
                    writer.write(annotated)
                if callback:
                    callback(index, total, alert)
                index += 1
            if index == 0:
                raise ValueError(f"No decodable frames: {video_path}")
            return deepcopy(self.post_processor.get_summary())
        finally:
            cap.release()
            if writer is not None:
                writer.release()


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="runs/output_alert.mp4")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    pipeline = AccidentDetectionPipeline(args.config)
    events = pipeline.process_video(args.video, args.output)
    Path(args.output).with_suffix(".json").write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Detected {len(events)} candidate incidents")
