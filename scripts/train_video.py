
"""Kaggle/local CLI using the exact notebook training implementation."""
import argparse
from src.training.train import train_model

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root")
    p.add_argument("--output", default="/kaggle/working/outputs/x3d_v3")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=182)
    p.add_argument("--num-frames", type=int, default=13)
    p.add_argument("--clip-seconds", type=float, default=4)
    p.add_argument("--max-hours", type=float, default=9)
    p.add_argument("--resume")
    p.add_argument("--no-pretrained", action="store_true")
    args = vars(p.parse_args())
    args["data_path"] = args.pop("manifest")
    args["output_dir"] = args.pop("output")
    args["pretrained"] = not args.pop("no_pretrained")
    print(train_model("video", **args))

if __name__ == "__main__":
    main()
