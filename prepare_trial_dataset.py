from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Helmet Detection_YOLOv8.v1i.yolov8"
DEST = ROOT / "trial_dataset_ready"

# Roboflow data.yaml class order:
# 0 = With Helmet, 1 = Without Helmet
# Your project expects:
# 0 = without_helmet, 1 = with_helmet
CLASS_MAP = {0: 1, 1: 0}

SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(
            f"Roboflow dataset folder not found:\n{SOURCE}\n"
            "Make sure the extracted folder is beside this script and its name matches."
        )

    # Avoid silently mixing old files with the new dataset.
    if DEST.exists() and any(DEST.rglob("*")):
        raise FileExistsError(
            f"Output folder already exists and is not empty:\n{DEST}\n"
            "Rename or move this folder before running the script again."
        )

    total_images = 0
    total_boxes = 0

    for source_split, target_split in SPLITS.items():
        src_images = SOURCE / source_split / "images"
        src_labels = SOURCE / source_split / "labels"
        dst_images = DEST / target_split / "images"
        dst_labels = DEST / target_split / "labels"

        if not src_images.is_dir() or not src_labels.is_dir():
            raise FileNotFoundError(
                f"Expected both folders:\n{src_images}\n{src_labels}"
            )

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        images = [
            p for p in src_images.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            raise ValueError(f"No images found in {src_images}")

        for image_path in images:
            label_path = src_labels / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label file for {image_path.name}")

            new_lines = []
            for line_no, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Bad YOLO label: {label_path}:{line_no}")
                old_id = int(float(parts[0]))
                if old_id not in CLASS_MAP:
                    raise ValueError(
                        f"Unexpected class ID {old_id} in {label_path}:{line_no}"
                    )
                parts[0] = str(CLASS_MAP[old_id])
                new_lines.append(" ".join(parts))
                total_boxes += 1

            shutil.copy2(image_path, dst_images / image_path.name)
            (dst_labels / label_path.name).write_text(
                "\n".join(new_lines) + ("\n" if new_lines else ""),
                encoding="utf-8",
            )
            total_images += 1

        print(f"Prepared {source_split} -> {target_split}: {len(images)} images")

    yaml_text = f"""path: {DEST.as_posix()}
train: train/images
val: val/images
test: test/images

nc: 2
names:
  0: without_helmet
  1: with_helmet
"""
    (DEST / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("\nDataset preparation completed.")
    print(f"Images copied: {total_images}")
    print(f"Bounding boxes remapped: {total_boxes}")
    print(f"Dataset config: {DEST / 'data.yaml'}")
    print("\nNext: in train_test_model.py change DATASET_ROOT to:")
    print('DATASET_ROOT = ROOT / "trial_dataset_ready"')


if __name__ == "__main__":
    main()
