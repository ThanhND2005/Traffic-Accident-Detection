"""
Tải và chuẩn bị bộ dữ liệu gán nhãn Bounding Box cho bài toán Fine-tune YOLO nhận diện Tai nạn & Ngã xe.
Hỗ trợ:
1. Tải tự động qua Roboflow Universe (Format YOLOv8/v11).
2. Tải qua Kaggle Hub / Kaggle API.
3. Kiểm tra tính toàn vẹn (Validation) của thư mục images và labels.
"""

import os
import sys
import argparse
from pathlib import Path

# Cấu hình UTF-8 cho Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def download_from_roboflow(api_key: str, workspace: str, project_name: str, version: int, output_dir: str):
    """Tải dataset Bounding Box từ Roboflow Universe."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("[-] Chưa cài đặt thư viện 'roboflow'. Đang tiến hành cài đặt...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "roboflow"])
        from roboflow import Roboflow

    if not api_key or api_key.strip() in ["YOUR_API_KEY", ""]:
        print("\n" + "=" * 65)
        print("🔑 HƯỚNG DẪN LẤY ROBOFLOW API KEY MIỄN PHÍ (Chỉ mất 1 phút):")
        print("   1. Đăng ký/Đăng nhập tại: https://app.roboflow.com")
        print("   2. Vào https://app.roboflow.com/account/api")
        print("   3. Sao chép 'Private API Key'")
        print("=" * 65)
        try:
            api_key = input("👉 Dán Roboflow API Key của bạn vào đây và Enter: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[-] Đã hủy thao tác.")
            sys.exit(1)

    if not api_key:
        print("[-] Lỗi: API Key không được để trống!")
        sys.exit(1)

    print(f"\n[*] Đang kết nối Roboflow: Workspace '{workspace}', Project '{project_name}', Version {version}...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"[*] Đang tải và giải nén dữ liệu format YOLOv8/v11 vào: {output_dir}...")
    dataset = project.version(version).download(model_format="yolov8", location=output_dir, overwrite=True)
    print(f"✅ Tải thành công! Thư mục dữ liệu: {dataset.location}")
    return dataset.location


def validate_dataset_structure(data_dir: str):
    """Kiểm tra số lượng ảnh và file nhãn trong dataset."""
    root = Path(data_dir)
    print("\n" + "=" * 50)
    print(f"📊 KIỂM TRA TẬP DỮ LIỆU: {root}")
    print("=" * 50)
    
    for split in ["train", "valid", "val", "test"]:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        
        # Nếu thư mục ảnh nằm trực tiếp dưới split
        if not img_dir.exists() and (root / split).exists():
            img_dir = root / split
            lbl_dir = root / split
            
        if img_dir.exists():
            imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
            lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
            print(f"   [{split.upper():5s}] Ảnh: {len(imgs):4d} files | Nhãn: {len(lbls):4d} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải Dataset Bounding Box cho YOLO Accident & Fall")
    parser.add_argument(
        "--source",
        type=str,
        default="roboflow",
        choices=["roboflow", "kaggle"],
        help="Nguồn tải dataset (roboflow hoặc kaggle)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow Private API Key",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default="yassine-pzpt7",
        help="Roboflow workspace",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="cadp",
        help="Roboflow project name (ví dụ: 'cadp', 'real-time-accident-detection')",
    )
    parser.add_argument(
        "--version",
        type=int,
        default=1,
        help="Phiên bản dataset trên Roboflow (mặc định: 1)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="datasets/accident_yolo",
        help="Thư mục lưu trữ dataset",
    )

    args = parser.parse_args()

    if args.source == "roboflow":
        download_from_roboflow(
            api_key=args.api_key,
            workspace=args.workspace,
            project_name=args.project,
            version=args.version,
            output_dir=args.output_dir,
        )
        validate_dataset_structure(args.output_dir)
