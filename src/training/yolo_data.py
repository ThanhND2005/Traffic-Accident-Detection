"""Audit YOLO detection data without modifying a mounted dataset."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_yolo_dataset(data_yaml, output_yaml, groups_csv, dataset_root=None):
    source = Path(data_yaml).resolve()
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if sorted(names) != list(range(len(names))) or not names or any(str(v).isdigit() for v in names.values()):
        raise ValueError("Use consecutive class IDs with descriptive names; verify class '0' manually")
    root = Path(dataset_root).resolve() if dataset_root else source.parent
    if dataset_root is None and cfg.get("path"):
        p = Path(cfg["path"])
        root = p.resolve() if p.is_absolute() or p.exists() else (source.parent / p).resolve()
    groups = pd.read_csv(groups_csv, dtype=str)
    required = {"image_path", "source_id", "split"}
    if not required.issubset(groups.columns) or groups[list(required)].isna().any().any():
        raise ValueError("groups.csv needs image_path (relative to dataset root), source_id, split")
    if (groups.groupby("source_id").split.nunique() > 1).any():
        raise ValueError("Frames from the same original video occur in different splits")
    group_map = {(root / row.image_path).resolve(): row for row in groups.itertuples()}
    if len(group_map) != len(groups):
        raise ValueError("Duplicate image_path in groups.csv")
    hashes, seen_paths, counts, split_counts = {}, set(), {}, {}
    normalized = {"path": str(root), "names": names, "nc": len(names)}
    for split in ("train", "val", "test"):
        if split not in cfg:
            if split == "test":
                continue
            raise ValueError(f"Missing {split}; create group split first (never borrow test)")
        entries = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
        images = []
        directories = []
        for entry in entries:
            directory = (root / entry).resolve()
            if not directory.is_dir():
                raise FileNotFoundError(f"Expected image directory: {directory}. Correct dataset_root/YAML paths explicitly.")
            directories.append(str(directory))
            images.extend(p.resolve() for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"Empty {split} split")
        counts[split] = [0] * len(names)
        split_counts[split] = len(images)
        for image in images:
            if image in seen_paths:
                raise ValueError(f"Image repeated in splits: {image}")
            seen_paths.add(image)
            row = group_map.get(image)
            if row is None or row.split != split:
                raise ValueError(f"Missing/wrong group metadata for {image}")
            # Exact duplicates are rejected across partitions; source grouping also
            # protects adjacent frames and re-encoded clips that hashes cannot find.
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes and hashes[digest] != split:
                raise ValueError(f"Identical images across splits: {image}")
            hashes[digest] = split
            parts = list(image.parts)
            if "images" not in parts:
                raise ValueError("Expected YOLO images/ and labels/ directory structure")
            parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
            label = Path(*parts).with_suffix(".txt")
            if not label.is_file():
                raise FileNotFoundError(f"Missing annotation {label}; reviewed background images need an empty .txt")
            for line in label.read_text().splitlines():
                values = np.array([float(v) for v in line.split()])
                if len(values) != 5 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid detection label: {label}")
                cls, x, y, w, h = values
                if cls != int(cls) or int(cls) not in names or min(x,y,w,h) < 0 or max(x,y,w,h) > 1 or min(w,h) <= 0:
                    raise ValueError(f"Invalid class/normalized bounding box: {label}")
                counts[split][int(cls)] += 1
        normalized[split] = directories[0] if len(directories) == 1 else directories
    if any(n == 0 for n in counts["train"]) or any(n == 0 for n in counts["val"]):
        raise ValueError(f"Some declared classes have no train/val labels: {counts}")
    output = Path(output_yaml)
    if output.resolve() == source:
        raise ValueError("Write the normalized YAML to working storage, not over input")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
    report = {"images": split_counts, "boxes_per_class": counts, "names": names,
              "source_yaml_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output, report
