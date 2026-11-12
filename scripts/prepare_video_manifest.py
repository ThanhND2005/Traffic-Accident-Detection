"""Build a SCAD clip manifest, preserving its official test split."""
import argparse
from pathlib import Path
import cv2
import pandas as pd
from src.training.data import read_manifest, split_groups


def prepare_scad(root, output, seed=42):
    root, output = Path(root).resolve(), Path(output)
    rows = []
    for filename, split in [("accident_train.txt", "train"), ("accident_test.txt", "test")]:
        for line in (root / filename).read_text(encoding="utf-8-sig").splitlines():
            relative = line.strip().strip("`")
            if not relative:
                continue
            p = Path(relative)
            category = p.parts[0].lower()
            if category not in {"anomalous", "normal"}:
                raise ValueError(f"Unknown label in official split: {line}")
            candidates = [root / "accident" / p, root / p]
            video = next((v for v in candidates if v.is_file()), None)
            if video is None:
                raise FileNotFoundError(relative)
            with video.open("rb") as f:
                if f.read(80).startswith(b"version https://git-lfs.github.com"):
                    raise ValueError(f"Run git lfs pull first: {video}")
            cap = cv2.VideoCapture(str(video))
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            if fps <= 0 or count <= 0:
                raise ValueError(f"Cannot decode {video}")
            rows.append(dict(clip_id=f"scad/{p.as_posix()}", video_path=str(video),
                source_id="scad/" + p.stem.rsplit("_", 1)[0], split=split,
                label=int(category == "anomalous"), start_sec=0.0, end_sec=count / fps,
                vehicle_type="unknown", camera_id="unknown", dataset="SCAD"))
    df = pd.DataFrame(rows)
    if (df.groupby("source_id").split.nunique() > 1).any():
        raise ValueError("Official train/test contains shared inferred source IDs; manually audit before using")
    train = split_groups(df[df.split == "train"], seed=seed)
    df = pd.concat([train, df[df.split == "test"]], ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    read_manifest(output)
    print(df.groupby(["split", "label"]).size().to_string())
    print("Review source_id against original footage; filenames cannot prove independence.")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scad-root", required=True)
    parser.add_argument("--output", default="datasets/video_manifest.csv")
    args = parser.parse_args()
    prepare_scad(args.scad_root, args.output)
