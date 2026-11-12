"""Small synthetic fixtures exercise training I/O, never measure accident accuracy."""
import numpy as np
import pandas as pd
import torch
import cv2
from src.training.train import train_model
from src.classifiers.video_classifier import VideoAccidentClassifier
from src.classifiers.lstm_classifier import TrajectoryAccidentClassifier
from src.features.motion_features import FEATURE_SCHEMA


def test_lstm_training_and_resumed_export(tmp_path):
    torch.set_num_threads(2)
    generator = np.random.default_rng(42)
    x = generator.normal(size=(8, 12, 15)).astype(np.float32)
    y = np.array([0, 1] * 4)
    cache = tmp_path / "features.npz"
    np.savez_compressed(cache, X=x, y=y, split=np.array(["train"]*4 + ["val"]*4),
        source_id=np.array([f"source{i}" for i in range(8)]),
        sample_id=np.array([f"sample{i}" for i in range(8)]), feature_schema=FEATURE_SCHEMA)
    first = train_model("lstm", cache, tmp_path/"first", epochs=2, batch_size=2,
                        workers=0, accumulation=1, max_hours=0)
    resumed = train_model("lstm", cache, tmp_path/"resumed", epochs=2, batch_size=2,
                          workers=0, accumulation=1, resume=tmp_path/"first/last.pt")
    assert first.is_file() and resumed.is_file()
    model = TrajectoryAccidentClassifier.load_from_checkpoint(resumed)
    assert model.feature_schema == FEATURE_SCHEMA and model.seq_len == 12
    assert 0 <= model.predict_proba(x[0]) <= 1
    assert (tmp_path/"resumed/last.pt").is_file()


def test_x3d_training_checkpoint_matches_inference(tmp_path):
    torch.set_num_threads(2)
    rows = []
    for i in range(8):
        video = tmp_path/f"{i}.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (32,32))
        assert writer.isOpened()
        for value in range(4):
            writer.write(np.full((32,32,3), 20 + i*10 + value*5, np.uint8))
        writer.release()
        rows.append(dict(clip_id=str(i), video_path=str(video), source_id=str(i),
                         split="train" if i < 4 else "val", label=i%2, start_sec=0, end_sec=1))
    manifest = tmp_path/"manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    best = train_model("video", manifest, tmp_path/"model", epochs=3, batch_size=2,
                       accumulation=1, workers=0, pretrained=False, num_frames=4, crop_size=32,
                       clip_seconds=1, patience=5)
    classifier = VideoAccidentClassifier(best, device="cpu")
    score = classifier.predict([np.zeros((32,32,3),np.uint8) for _ in range(4)])
    assert 0 <= score <= 1
    assert classifier.num_frames == 4 and classifier.clip_seconds == 1
