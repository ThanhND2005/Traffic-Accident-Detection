import pytest
import numpy as np
from src.classifiers.rule_based import RuleBasedAccidentDetector
from src.postprocessing.post_processor import PostProcessor

def test_multi_vehicle_clustering():
    detector = RuleBasedAccidentDetector()
    
    # 3 vehicles in collision: A with B, B with C
    pair_candidates = [
        {
            "frame_id": 100,
            "tracks": [1, 2],
            "score": 0.75,
            "rules_triggered": 2,
            "reasons": "decel_a(10->2) + iou(0.2)",
            "bbox": [10.0, 10.0, 50.0, 50.0],
        },
        {
            "frame_id": 100,
            "tracks": [2, 3],
            "score": 0.80,
            "rules_triggered": 2,
            "reasons": "spin_b(60°) + iou(0.25)",
            "bbox": [30.0, 30.0, 80.0, 80.0],
        }
    ]
    
    current_items = [
        {"track_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0]},
        {"track_id": 2, "bbox": [30.0, 30.0, 60.0, 60.0]},
        {"track_id": 3, "bbox": [50.0, 50.0, 80.0, 80.0]},
        {"track_id": 4, "bbox": [200.0, 200.0, 250.0, 250.0]}, # separate vehicle
    ]
    
    clusters = detector.cluster_multi_vehicle_candidates(pair_candidates, current_items, current_frame=100)
    assert len(clusters) == 1
    c = clusters[0]
    assert c["num_vehicles"] == 3
    assert set(c["tracks"]) == {1, 2, 3}
    assert 4 not in c["tracks"]
    assert c["score"] >= 0.80
    assert c["bbox"] == [10.0, 10.0, 80.0, 80.0]

def test_post_processor_multi_vehicle_extension():
    pp = PostProcessor(temporal_window=3, min_consecutive_alerts=2, fps=30.0)
    
    # Frame 1: pair (1, 2)
    c1 = {
        "frame_id": 10,
        "tracks": [1, 2],
        "score": 0.75,
        "bbox": [10.0, 10.0, 50.0, 50.0],
        "reasons": "decel + iou",
    }
    # Frame 2: pair (1, 2)
    c2 = {
        "frame_id": 11,
        "tracks": [1, 2],
        "score": 0.85,
        "bbox": [10.0, 10.0, 50.0, 50.0],
        "reasons": "decel + iou",
    }
    pp.process_frame_candidate(10, c1)
    conf = pp.process_frame_candidate(11, c2)
    assert conf is not None
    assert set(conf["tracks"]) == {1, 2}
    
    # Frame 15: vehicle 3 crashes into them
    c3 = {
        "frame_id": 15,
        "tracks": [2, 3],
        "score": 0.90,
        "bbox": [20.0, 20.0, 80.0, 80.0],
        "reasons": "multi_vehicle_crash",
    }
    pp.process_frame_candidate(15, c3)
    
    # The active incident expands, while its earlier alert remains a snapshot.
    active = pp.active_incidents[-1]
    assert set(active["tracks"]) == {1, 2, 3}
    assert active["num_vehicles"] == 3
    assert active["frame_end"] == 15
    logged = pp.get_summary()[-1]
    assert set(logged["tracks"]) == {1, 2}
    assert logged["frame_end"] == 11


def test_trajectory_lstm_checkpoint_load(tmp_path):
    import torch
    from src.classifiers.lstm_classifier import TrajectoryAccidentClassifier

    model = TrajectoryAccidentClassifier(input_dim=15, hidden_dim=32, num_layers=1)
    ckpt_path = str(tmp_path / "lstm_test.pt")
    
    # Simulate saving checkpoint with a numpy scalar (e.g. from roc_auc_score)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"input_dim": 15, "hidden_dim": 32, "num_layers": 1},
        "best_auc": np.float64(0.88),
    }, ckpt_path)

    loaded_model = TrajectoryAccidentClassifier.load_from_checkpoint(ckpt_path, device="cpu")
    assert loaded_model is not None

    # Test inference
    dummy_seq = np.random.randn(30, 15).astype(np.float32)
    prob = loaded_model.predict_proba(dummy_seq, device="cpu")
    assert 0.0 <= prob <= 1.0


def test_fusion_checkpoint_load(tmp_path):
    import torch
    from src.fusion.fusion import AccidentFusion

    fusion = AccidentFusion(method="mlp")
    ckpt_path = str(tmp_path / "fusion_test.pt")
    fusion.save_checkpoint(ckpt_path)

    loaded_fusion = AccidentFusion.load_from_checkpoint(ckpt_path)
    assert loaded_fusion is not None
    fused_score = loaded_fusion.fuse(0.8, 0.7)
    assert 0.0 <= fused_score <= 1.0
