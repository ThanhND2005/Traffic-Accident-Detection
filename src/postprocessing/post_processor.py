"""Time based, per-incident confirmation and suppression of repeated alerts."""
from collections import deque
from copy import deepcopy
import math
import numpy as np
from ..features.motion_features import compute_iou


class PostProcessor:
    def __init__(self, temporal_window=10, min_consecutive_alerts=3,
                 nms_temporal_seconds=3.0, cooldown_seconds=5.0,
                 high_confidence_thresh=0.85, warning_thresh=0.6, fps=30.0,
                 window_seconds=None, min_duration_seconds=0.0,
                 spatial_iou_threshold=0.1, **kwargs):
        if not 0 <= warning_thresh <= high_confidence_thresh <= 1:
            raise ValueError("Require 0 <= warning_thresh <= high_confidence_thresh <= 1")
        if temporal_window < 1 or not 1 <= min_consecutive_alerts <= temporal_window:
            raise ValueError("Require 1 <= min_consecutive_alerts <= temporal_window")
        if min(nms_temporal_seconds, cooldown_seconds, min_duration_seconds) < 0:
            raise ValueError("Durations must be non-negative")
        if window_seconds is not None and window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.temporal_window = temporal_window
        self.min_consecutive_alerts = min_consecutive_alerts  # k observations in window
        self.nms_seconds = nms_temporal_seconds
        self.cooldown_seconds = cooldown_seconds
        self.window_seconds = window_seconds
        self.min_duration_seconds = min_duration_seconds
        self.spatial_iou_threshold = spatial_iou_threshold
        self.high_thresh = high_confidence_thresh
        self.warning_thresh = warning_thresh
        self.set_fps(fps)
        self.reset()

    def set_fps(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be positive and finite")
        self.fps = float(fps)
        self.nms_frames = round(self.nms_seconds * fps)
        self.cooldown_frames = round(self.cooldown_seconds * fps)

    def reset(self):
        self.history_buffer = deque()
        self.confirmed_events = []
        self.active_incidents = []
        self.last_alert_frame = -999999
        self.event_counter = 0

    def _related(self, a, b):
        # Scene scores have no object localization; don't merge with all objects.
        if a.get("scope") == "scene" or b.get("scope") == "scene":
            return a.get("scope") == b.get("scope") == "scene"
        if set(a.get("tracks", [])) & set(b.get("tracks", [])):
            return True
        ab, bb = a.get("bbox", []), b.get("bbox", [])
        return len(ab) == len(bb) == 4 and compute_iou(np.asarray(ab), np.asarray(bb)) >= self.spatial_iou_threshold

    @staticmethod
    def _merge(event, raw, frame_id):
        event["tracks"] = sorted(set(event.get("tracks", [])) | set(raw.get("tracks", [])))
        event["num_vehicles"] = len(event["tracks"])
        event["frame_end"] = frame_id
        event["score"] = max(event["score"], float(raw["score"]))
        a, b = event.get("bbox", []), raw.get("bbox", [])
        if len(a) == len(b) == 4:
            event["bbox"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]

    def _record_alert(self, incident, frame_id, frame_start, incident_id=None):
        """Store a snapshot so later score changes cannot rewrite the alert history."""
        self.event_counter += 1
        timestamp = frame_id / self.fps
        alert = deepcopy(incident)
        alert.update(event_id=self.event_counter,
                     incident_id=incident_id if incident_id is not None else self.event_counter,
                     frame_start=frame_start, frame_end=frame_id,
                     timestamp_sec=timestamp,
                     timestamp_str=f"{int(timestamp // 60):02d}:{timestamp % 60:04.1f}")
        self.confirmed_events.append(alert)
        self.last_alert_frame = frame_id
        return alert

    def process_frame_candidates(self, frame_id, candidates):
        window = self.window_seconds or self.temporal_window / self.fps
        cutoff = frame_id - round(window * self.fps)
        while self.history_buffer and self.history_buffer[0][0] <= cutoff:
            self.history_buffer.popleft()
        alerts = []
        # Highest score first prevents a WARNING and CRITICAL being emitted for
        # the same incident from two candidates on one frame.
        for raw in sorted(candidates, key=lambda item: float(item.get("score", 0)), reverse=True):
            score = float(raw.get("score", 0))
            if not math.isfinite(score) or not self.warning_thresh <= score <= 1:
                continue
            related_event = next((e for e in reversed(self.active_incidents)
                                  if frame_id - e["frame_end"] <= max(self.nms_frames, self.cooldown_frames)
                                  and self._related(e, raw)), None)
            if related_event is not None:
                previous_level = related_event["level"]
                self._merge(related_event, raw, frame_id)
                if previous_level == "WARNING" and related_event["score"] >= self.high_thresh:
                    related_event["level"] = "CRITICAL"
                    related_event["reasons"] = raw.get("reasons", related_event.get("reasons", "incident_candidate"))
                    alerts.append(self._record_alert(related_event, frame_id, frame_id,
                                                      incident_id=related_event["incident_id"]))
                continue
            self.history_buffer.append((frame_id, deepcopy(raw)))
            # Several candidates from one frame are only ONE temporal observation.
            observations = {}
            for f, old in self.history_buffer:
                if self._related(raw, old):
                    if f not in observations or old["score"] > observations[f]["score"]:
                        observations[f] = old
            if len(observations) < self.min_consecutive_alerts:
                continue
            if (frame_id - min(observations)) / self.fps < self.min_duration_seconds:
                continue
            best = max(observations.values(), key=lambda e: e["score"])
            event = deepcopy(best)
            event["reasons"] = best.get("reasons", "incident_candidate")
            for old in observations.values():
                self._merge(event, old, frame_id)
            event["level"] = "CRITICAL" if event["score"] >= self.high_thresh else "WARNING"
            alert = self._record_alert(event, frame_id, min(observations))
            self.active_incidents.append(deepcopy(alert))
            alerts.append(alert)
            self.history_buffer = deque((f, e) for f, e in self.history_buffer if not self._related(event, e))
        return alerts

    def process_frame_candidate(self, frame_id, candidate_event):
        alerts = self.process_frame_candidates(frame_id, [candidate_event] if candidate_event else [])
        return alerts[0] if alerts else None

    def get_summary(self):
        return self.confirmed_events
