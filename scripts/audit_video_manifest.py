
"""Audit temporal labels, decoding, duplicate content and vehicle coverage before training."""
import argparse
import hashlib
import json
from pathlib import Path
from src.training.data import read_manifest, read_clip, VideoDataset

def audit(manifest, data_root=None, clip_seconds=4.0, hash_files=False):
    rows = read_manifest(manifest, data_root)
    VideoDataset(rows, clip_seconds=clip_seconds)
    seen = {}
    if hash_files:
        for path, subset in rows.groupby("resolved_path"):
            h = hashlib.sha256()
            with open(path, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            digest, split = h.hexdigest(), subset.iloc[0].split
            if digest in seen and seen[digest] != split:
                raise ValueError("Identical video content across splits: " + path)
            seen[digest] = split
    for row in rows.itertuples():
        read_clip(row.resolved_path, row.start_sec, row.end_sec, num_frames=2)
    counts = rows.groupby(["split", "label"]).size().to_dict()
    report = {"clips": len(rows), "sources": int(rows.source_id.nunique()),
              "counts": {str(k): int(v) for k, v in counts.items()},
              "content_hash_checked": hash_files, "warnings": []}
    for split in ("train", "val"):
        if rows.loc[rows.split == split, "label"].nunique() != 2:
            raise ValueError("Both labels required in " + split)
    if "vehicle_type" in rows:
        report["vehicle_coverage"] = [
            {"split": s, "label": int(y), "vehicle_type": v, "clips": int(n)}
            for (s,y,v), n in rows.fillna({"vehicle_type":"unknown"}).groupby(
                ["split", "label", "vehicle_type"]).size().items()]
        for split in ("train", "val", "test"):
            positive = rows[(rows.split == split) & (rows.label == 1)]
            if not positive.vehicle_type.fillna("").str.contains(
                    r"motorcycle|motorbike", case=False, regex=True).any():
                report["warnings"].append("No labeled motorcycle accident in " + split)
    else:
        report["warnings"].append("vehicle_type missing: motorcycle coverage cannot be verified")
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--clip-seconds", type=float, default=4)
    parser.add_argument("--hash-files", action="store_true")
    parser.add_argument("--output", default="/kaggle/working/outputs/data_audit.json")
    args = vars(parser.parse_args())
    output = Path(args.pop("output"))
    report = audit(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
