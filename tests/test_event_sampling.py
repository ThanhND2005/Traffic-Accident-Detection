
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from src.training.data import sample_window, VideoDataset, read_manifest
from src.detection.yolo_detector import YOLODetector

def test_positive_windows_keep_collision_and_aftermath():
    row = pd.Series(dict(start_sec=0, end_sec=30, label=1,
                         event_start_sec=8, event_end_sec=9))
    for augment in (False, True):
        for _ in range(100):
            start, end = sample_window(row, 4, augment)
            assert 0 <= start <= 8 and 9 <= end <= 30
            assert end - start == pytest.approx(4)

def test_long_weak_positive_is_rejected_before_training():
    rows = pd.DataFrame([dict(clip_id="weak", start_sec=0, end_sec=30, label=1)])
    with pytest.raises(ValueError, match="annotate"):
        VideoDataset(rows)

def test_normal_sampling_and_short_positive():
    row = pd.Series(dict(start_sec=0, end_sec=30, label=0))
    assert sample_window(row, 4) == (13, 17)
    row = pd.Series(dict(start_sec=8, end_sec=10, label=1))
    assert sample_window(row, 4) == (8, 10)

def test_event_bounds_and_path_alias_leakage(tmp_path):
    rows = [dict(clip_id="a", source_id="a", split="train", label=1,
                 video_path="v.mp4", start_sec=0, end_sec=10,
                 event_start_sec=8, event_end_sec=11)]
    p = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    with pytest.raises(ValueError, match="event timestamps"):
        read_manifest(p, check_files=False)
    rows[0]["event_end_sec"] = 9
    rows.append({**rows[0], "clip_id": "b", "source_id": "b",
                 "split": "val", "video_path": "./v.mp4"})
    pd.DataFrame(rows).to_csv(p, index=False)
    with pytest.raises(ValueError, match="resolved_path"):
        read_manifest(p, check_files=False)

@pytest.mark.parametrize("names", [{0:"truck", 1:"motorbike", 2:"car"}, ["truck", "motorbike", "car"]])
def test_custom_motorcycle_id_is_retained(monkeypatch, names):
    monkeypatch.setattr(YOLODetector, "_load_model",
                        lambda self: setattr(self, "model", SimpleNamespace(names=names)))
    detector = YOLODetector(target_classes=[3, 7], target_class_names=["motorbike", "car"])
    assert detector.target_classes == [1, 2]

def test_video_audit_coverage_and_content_leakage(tmp_path):
    import cv2
    from scripts.audit_video_manifest import audit
    rows = []
    for i in range(4):
        video = tmp_path / f"{i}.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32,32))
        assert writer.isOpened()
        for _ in range(4):
            writer.write(np.full((32,32,3), i * 40, np.uint8))
        writer.release()
        rows.append(dict(clip_id=str(i), source_id=str(i), video_path=video.name,
                         label=i % 2, split="train" if i < 2 else "val",
                         start_sec=0, end_sec=1, vehicle_type="motorcycle"))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    report = audit(manifest, hash_files=True)
    assert report["clips"] == 4 and report["content_hash_checked"]
    assert report["warnings"] == ["No labeled motorcycle accident in test"]
    (tmp_path / "2.avi").write_bytes((tmp_path / "0.avi").read_bytes())
    with pytest.raises(ValueError, match="Identical video"):
        audit(manifest, hash_files=True)
