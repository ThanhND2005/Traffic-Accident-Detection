"""Small GPU training loop with strict provenance and resumable checkpoints."""
from pathlib import Path
import json
import random
import time
import warnings
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score
from .data import read_manifest, manifest_digest, VideoDataset
from ..classifiers.video_classifier import build_video_model, VIDEO_SCHEMA
from ..classifiers.lstm_classifier import TrajectoryAccidentClassifier
from ..features.motion_features import FEATURE_SCHEMA


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    import cv2
    cv2.setNumThreads(0)


def _restore_scaler(scaler, scaler_state):
    if not scaler.is_enabled():
        return
    if scaler_state:
        scaler.load_state_dict(scaler_state)
    else:
        warnings.warn(
            "Checkpoint has no AMP GradScaler state; using a fresh scaler. "
            "Model, optimizer, scheduler and epoch are still restored, but "
            "this is not an exact numerical resume.",
            RuntimeWarning,
            stacklevel=2,
        )


def train_model(kind, data_path, output_dir, data_root=None, epochs=20, batch_size=4,
                accumulation=4, workers=2, patience=5, seed=42, resume=None,
                max_hours=9.0, pretrained=True, num_frames=13, crop_size=182,
                clip_seconds=4.0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if min(epochs, batch_size, accumulation) < 1 or workers < 0:
        raise ValueError("Invalid training parameters")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    digest = manifest_digest(data_path)
    metadata = {"kind": kind, "data_sha256": digest, "seed": seed,
                "training_schema": "event_anchored_v2", "batch_size": batch_size,
                "accumulation": accumulation, "workers": workers}
    if kind == "video":
        frame = read_manifest(data_path, data_root)
        train_rows, val_rows = frame[frame.split == "train"], frame[frame.split == "val"]
        train_ds = VideoDataset(train_rows, num_frames, crop_size, clip_seconds, augment=True)
        val_ds = VideoDataset(val_rows, num_frames, crop_size, clip_seconds)
        train_labels, val_labels = train_rows.label.to_numpy(), val_rows.label.to_numpy()
        model = build_video_model(pretrained=pretrained and resume is None)
        head_params = list(model.blocks[-1].proj.parameters())
        head_ids = {id(p) for p in head_params}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        groups = [{"params": backbone, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}]
        metadata.update(preprocess_schema=VIDEO_SCHEMA, num_frames=num_frames,
                        crop_size=crop_size, clip_seconds=clip_seconds)
        val_ids = val_rows.clip_id.to_numpy(dtype=str)
        val_sources = val_rows.source_id.to_numpy(dtype=str)
    elif kind == "lstm":
        data = np.load(data_path, allow_pickle=False)
        required = {"X", "y", "split", "source_id", "feature_schema", "sample_id"}
        if not required.issubset(data.files) or str(data["feature_schema"]) != FEATURE_SCHEMA:
            raise ValueError("Feature cache lacks matching schema/provenance; regenerate with notebook 05")
        x, y, splits, sources = data["X"], data["y"], data["split"], data["source_id"]
        if x.ndim != 3 or x.shape[-1] != 15 or not np.isfinite(x).all():
            raise ValueError("Invalid motion features")
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("Feature labels must be 0/1")
        for source in np.unique(sources):
            if len(np.unique(splits[sources == source])) != 1:
                raise ValueError("Source leakage in motion feature cache")
        train_mask, val_mask = splits == "train", splits == "val"
        train_labels, val_labels = y[train_mask], y[val_mask]
        train_ds = TensorDataset(torch.tensor(x[train_mask]).float(), torch.tensor(train_labels).float().reshape(-1, 1))
        val_ds = TensorDataset(torch.tensor(x[val_mask]).float(), torch.tensor(val_labels).float().reshape(-1, 1))
        model = TrajectoryAccidentClassifier()
        groups = [{"params": model.parameters(), "lr": 1e-3}]
        metadata.update(feature_schema=FEATURE_SCHEMA, seq_len=x.shape[1],
                        config={"input_dim": 15, "hidden_dim": 64, "num_layers": 2, "dropout": 0.3})
        val_ids, val_sources = data["sample_id"][val_mask], sources[val_mask]
    else:
        raise ValueError("kind must be video or lstm")
    if len(np.unique(train_labels)) != 2 or len(np.unique(val_labels)) != 2:
        raise ValueError("Both labels are required in train and val")
    loader_generator = torch.Generator().manual_seed(seed)
    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=device == "cuda",
                  worker_init_fn=seed_worker, persistent_workers=False)
    train_loader = DataLoader(train_ds, shuffle=True, generator=loader_generator, **kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **kwargs)
    model.to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # The existing LSTM outputs probabilities; use FP32 BCE there. X3D uses AMP logits.
    amp = kind == "video" and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos_weight = float((train_labels == 0).sum() / (train_labels == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    start_epoch, best_ap, bad_epochs, history = 0, -1.0, 0, []
    best_state = None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        for key, value in metadata.items():
            if state.get(key) != value:
                raise ValueError(f"Resume metadata mismatch: {key}")
        if state.get("epochs") != epochs:
            raise ValueError("Keep epochs unchanged for exact resume")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_scaler(scaler, state.get("scaler"))
        start_epoch, best_ap, bad_epochs = state["epoch"] + 1, state["best_ap"], state["bad_epochs"]
        history, best_state = state["history"], state["best_model_state_dict"]
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        loader_generator.set_state(state["loader_rng"])
        if device == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        if kind == "video":
            # Warm up the new head, then unfreeze the backbone at its smaller LR.
            for parameter in backbone:
                parameter.requires_grad_(epoch >= 2)
            if epoch < 2:
                for module in model.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                predictions = model(x).reshape(-1, 1)
                if kind == "video":
                    loss = criterion(predictions, y)
                else:
                    loss = nn.functional.binary_cross_entropy(predictions.float(), y,
                        weight=torch.where(y > 0, pos_weight, 1.0))
            # Normalize the final incomplete accumulation group correctly.
            group_start = (i // accumulation) * accumulation * batch_size
            group_samples = min(accumulation * batch_size, len(train_ds) - group_start)
            scaler.scale(loss * len(x) / group_samples).backward()
            loss_sum += float(loss.detach()) * len(x)
            if (i + 1) % accumulation == 0 or i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        model.eval()
        probabilities = []
        with torch.inference_mode():
            for x, _ in val_loader:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    prediction = model(x.to(device)).float()
                probabilities.extend((prediction.sigmoid() if kind == "video" else prediction).cpu().flatten().tolist())
        ap = float(average_precision_score(val_labels, probabilities))
        record = dict(epoch=epoch, train_loss=loss_sum / len(train_ds), val_ap=ap,
                      val_roc_auc=float(roc_auc_score(val_labels, probabilities)))
        history.append(record)
        print(json.dumps(record), flush=True)
        if ap > best_ap:
            best_ap, bad_epochs = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({**metadata, "model_state_dict": best_state, "best_ap": best_ap, "epoch": epoch}, output / "best.pt")
            np.savez_compressed(output / "val_predictions.npz", probabilities=probabilities,
                                labels=val_labels, sample_id=val_ids, source_id=val_sources,
                                split=np.full(len(val_labels), "val"), data_sha256=digest)
        else:
            bad_epochs += 1
        state = {**metadata, "model_state_dict": model.state_dict(), "best_model_state_dict": best_state,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "epochs": epochs,
                 "best_ap": best_ap, "bad_epochs": bad_epochs, "history": history,
                 "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
                 "python_rng": random.getstate(), "loader_rng": loader_generator.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}
        torch.save(state, output / "last.tmp.pt")
        (output / "last.tmp.pt").replace(output / "last.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if bad_epochs >= patience or time.monotonic() - started >= max_hours * 3600:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint produced")
    if not (output / "best.pt").exists():
        torch.save({**metadata, "model_state_dict": best_state, "best_ap": best_ap}, output / "best.pt")
    return output / "best.pt"
