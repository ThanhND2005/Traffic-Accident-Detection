"""Explicit labels and source-level splits, shared by all training notebooks."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from ..classifiers.video_classifier import preprocess_frames

REQUIRED = {"clip_id", "video_path", "source_id", "split", "label", "start_sec", "end_sec"}


def read_manifest(path, data_root=None, check_files=True):
    path = Path(path)
    df = pd.read_csv(path, dtype={"clip_id": str, "source_id": str})
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    if df.empty or df[list(REQUIRED)].isna().any().any():
        raise ValueError("Manifest is empty or contains missing required values")
    if df.clip_id.duplicated().any():
        raise ValueError("clip_id must be unique")
    if not set(df.label).issubset({0, 1}) or not set(df.split).issubset({"train", "val", "calibration", "test"}):
        raise ValueError("Use labels 0/1 and split train/val/calibration/test")
    bounds = df[["start_sec", "end_sec"]].to_numpy(dtype=float)
    if not np.isfinite(bounds).all() or (df.start_sec < 0).any() or (df.end_sec <= df.start_sec).any():
        raise ValueError("Invalid clip timestamps")
    for field in ("source_id", "video_path"):
        if (df.groupby(field).split.nunique() > 1).any():
            raise ValueError(f"Data leakage: {field} appears in multiple splits")
    root = Path(data_root) if data_root else path.parent
    df["resolved_path"] = [str((root / str(p)).resolve()) for p in df.video_path]
    if (df.groupby("resolved_path").split.nunique() > 1).any():
        raise ValueError("Data leakage: resolved_path appears in multiple splits")
    event_columns = {"event_start_sec", "event_end_sec"}
    if event_columns & set(df.columns):
        if not event_columns.issubset(df.columns):
            raise ValueError("Provide both event_start_sec and event_end_sec")
        annotated = df[list(event_columns)].notna().any(axis=1)
        events = df.loc[annotated]
        bounds = events[["event_start_sec", "event_end_sec"]].to_numpy(dtype=float)
        if (not np.isfinite(bounds).all() or (events.label != 1).any()
                or (events.event_start_sec < events.start_sec).any()
                or (events.event_end_sec > events.end_sec).any()
                or (events.event_end_sec <= events.event_start_sec).any()):
            raise ValueError("Invalid event timestamps: require positive label and event inside clip")
    if check_files:
        for p in df.resolved_path.unique():
            if not Path(p).is_file():
                raise FileNotFoundError(p)
            with open(p, "rb") as f:
                if f.read(80).startswith(b"version https://git-lfs.github.com"):
                    raise ValueError(f"Git LFS pointer is not a video: {p}")
    return df


def manifest_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_groups(frame, val_fraction=0.2, seed=42):
    """Only split the supplied training pool; preserve any official test separately."""
    from sklearn.model_selection import GroupShuffleSplit
    for train, val in GroupShuffleSplit(n_splits=100, test_size=val_fraction, random_state=seed).split(
            frame, frame.label, frame.source_id):
        if frame.iloc[train].label.nunique() == frame.iloc[val].label.nunique() == 2:
            result = frame.copy()
            result["split"] = "train"
            result.loc[result.index[val], "split"] = "val"
            return result
    raise ValueError("Not enough independent source groups containing both labels for train/val")


def read_clip(path, start_sec, end_sec, num_frames=13):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError(f"Unreadable video: {path}")
        if end_sec > count / fps + 0.15:
            raise ValueError(f"Annotation exceeds video duration: {path}")
        first = min(count - 1, max(0, round(start_sec * fps)))
        last = min(count - 1, max(first, round(end_sec * fps) - 1))
        indices = np.linspace(first, last, num_frames).round().astype(int)
        wanted = set(indices.tolist())
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        decoded = {}
        for i in range(first, last + 1):
            ok = cap.grab()
            if not ok:
                if first > 0 and len(decoded) == 0:
                    cap.release()
                    cap = cv2.VideoCapture(str(path))
                    decoded = {}
                    for j in range(last + 1):
                        ok = cap.grab()
                        if not ok:
                            break
                        if j in wanted:
                            _, frame = cap.retrieve()
                            if frame is not None:
                                decoded[j] = frame
                    break
                else:
                    break
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    decoded[i] = frame
                elif len(decoded) == 0:
                    raise ValueError(f"Decode failed: {path}, frame {i}")
        if not decoded:
            raise ValueError(f"Decode failed: {path}, no decodable frames")
        available = sorted(decoded.keys())
        return [decoded.get(i, decoded[available[-1]]) for i in indices]
    finally:
        cap.release()



def sample_window(row, clip_seconds, augment=False):
    """Keep the event onset plus visible aftermath inside positive training windows."""
    start, end = float(row.start_sec), float(row.end_sec)
    if end - start <= clip_seconds:
        return start, end
    low, high = start, end - clip_seconds
    if row.label == 1:
        onset = float(row.get("event_start_sec", np.nan))
        finish = float(row.get("event_end_sec", np.nan))
        if not np.isfinite([onset, finish]).all():
            raise ValueError("Long positive clips require event timestamps")
        # Include onset and up to half a window of the annotated incident.
        anchor_end = min(finish, onset + clip_seconds / 2)
        low = max(low, anchor_end - clip_seconds)
        high = min(high, onset)
        if low > high:
            raise ValueError("Event does not fit the labeled clip")
    start = float(np.random.uniform(low, high)) if augment else (low + high) / 2
    return start, start + clip_seconds

class VideoDataset(Dataset):
    def __init__(self, rows, num_frames=13, crop_size=182, clip_seconds=4.0, augment=False):
        if num_frames < 2 or crop_size < 1 or not np.isfinite(clip_seconds) or clip_seconds <= 0:
            raise ValueError("Invalid video sampling parameters")
        self.rows = rows.reset_index(drop=True)
        for _, row in self.rows.iterrows():
            if (row.label == 1 and row.end_sec - row.start_sec > clip_seconds
                    and pd.isna(row.get("event_start_sec", np.nan))):
                raise ValueError(f"Positive clip {row.clip_id} is longer than clip_seconds; "
                                 "annotate event_start_sec/event_end_sec or trim the labeled clip")
        self.num_frames, self.crop_size = num_frames, crop_size
        self.clip_seconds, self.augment = clip_seconds, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        start, end = float(row.start_sec), float(row.end_sec)
        start, end = sample_window(row, self.clip_seconds, self.augment)
        frames = read_clip(row.resolved_path, start, end, self.num_frames)
        # The same augmentation is applied to every frame to preserve motion.
        if self.augment:
            flip = np.random.random() < 0.5
            gain = np.random.uniform(0.85, 1.15)
            frames = [np.clip((f[:, ::-1] if flip else f) * gain, 0, 255).astype(np.uint8) for f in frames]
        return preprocess_frames(frames, self.num_frames, self.crop_size), torch.tensor([float(row.label)])
