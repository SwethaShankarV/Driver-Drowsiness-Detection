"""
Convert a YOLO-format dataset (dataset.yaml + train/val/test images and labels)
into the folder-by-class layout expected by EyeStateDataset:
  output_dir/train/open/, output_dir/train/closed/, (optional yawn)
  output_dir/val/open/, output_dir/val/closed/, etc.

Expects archive/merged_dataset/ with:
  dataset.yaml (path, train, val, names or nc+names)
  train/images/, train/labels/
  val/images/, val/labels/
  test/images/, test/labels/ (optional)

Each label .txt has one line per object: "class_id x_center y_center width height" (normalized).
We assign each image to a single class by majority vote (or first label if tie).
"""

import argparse
import os
import shutil
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


def load_yaml(path):
    with open(path) as f:
        if yaml:
            return yaml.safe_load(f)
        # minimal no-dependency parse for simple key: value
        data = {}
        for line in f:
            line = line.strip()
            if ":" in line and not line.startswith("#"):
                k, v = line.split(":", 1)
                data[k.strip()] = v.strip().strip("'\"")
        return data


def main():
    parser = argparse.ArgumentParser(description="Convert YOLO dataset to folder-by-class for training")
    parser.add_argument(
        "--yolo_root",
        type=str,
        default="archive/merged_dataset",
        help="Path to YOLO dataset root (contains dataset.yaml, train/, val/, etc.)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/merged_converted",
        help="Output root for train/open, train/closed, val/open, val/closed",
    )
    parser.add_argument("--symlink", action="store_true", help="Use symlinks instead of copying images")
    args = parser.parse_args()

    root = Path(args.yolo_root)
    if not root.exists():
        print(f"Error: {root} does not exist.")
        return

    yaml_path = root / "dataset.yaml"
    if not yaml_path.exists():
        print(f"Error: {yaml_path} not found.")
        return

    data = load_yaml(yaml_path)
    # YOLO format: names: {0: 'open_eye', 1: 'closed_eye', 2: 'yawn'} or names: ['open_eye', 'closed_eye', 'yawn']
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    elif not isinstance(names, (list, tuple)):
        names = ["open_eye", "closed_eye", "yawn"][: data.get("nc", 3)]

    # Map to folder names: open_eye -> open, closed_eye -> closed, yawn -> yawn
    def to_folder(name):
        n = name.lower()
        if "open" in n and "eye" in n:
            return "open"
        if "closed" in n or "close" in n:
            return "closed"
        if "yawn" in n:
            return "yawn"
        return name.replace(" ", "_").lower()

    class_folders = [to_folder(n) for n in names]

    out_root = Path(args.output)

    for split in ("train", "val", "test"):
        im_dir = root / split / "images"
        lb_dir = root / split / "labels"
        if not im_dir.exists() or not lb_dir.exists():
            continue
        for im_path in im_dir.iterdir():
            if im_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            stem = im_path.stem
            lb_path = lb_dir / f"{stem}.txt"
            if not lb_path.exists():
                continue
            # Majority vote over labels
            counts = {i: 0 for i in range(len(class_folders))}
            with open(lb_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if parts:
                        cid = int(parts[0])
                        if 0 <= cid < len(counts):
                            counts[cid] += 1
            chosen = max(range(len(counts)), key=lambda i: counts[i])
            folder = class_folders[chosen]
            dest_dir = out_root / split / folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / im_path.name
            if args.symlink:
                try:
                    dest_file.symlink_to(im_path.resolve())
                except OSError:
                    shutil.copy2(im_path, dest_file)
            else:
                shutil.copy2(im_path, dest_file)
        print(f"Converted {split} -> {out_root / split}")

    print(f"Done. Train with: python scripts/train.py --data {args.output}")


if __name__ == "__main__":
    main()
