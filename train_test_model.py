from pathlib import Path
import math

import cv2
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "trial_dataset_ready"
DATA_YAML = DATASET_ROOT / "data.yaml"
ROAD_MODEL = (
    ROOT / "runs" / "detect" / "helmet_detection" / "weights" / "best.pt"
)
RUNS_DIR = ROOT / "runs" / "detect"
RUN_NAME = "test_helmet_detection"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "without_helmet", 1: "with_helmet"}


def validate_dataset_config() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset configuration was not found: {DATA_YAML}")

    config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Dataset configuration must be a YAML mapping: {DATA_YAML}")

    names = config.get("names")
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != CLASS_NAMES or config.get("nc") != len(CLASS_NAMES):
        raise ValueError(
            f"Expected nc={len(CLASS_NAMES)} and names={CLASS_NAMES}; "
            f"found nc={config.get('nc')} and names={names}"
        )

    configured_root = Path(config.get("path", DATASET_ROOT))
    if not configured_root.is_absolute():
        configured_root = (DATA_YAML.parent / configured_root).resolve()
    else:
        configured_root = configured_root.resolve()

    for split in ("train", "val", "test"):
        split_path = config.get(split)
        if not isinstance(split_path, str):
            raise ValueError(f"Dataset config must define one {split} path.")
        image_dir = configured_root / split_path
        expected_dir = DATASET_ROOT / split / "images"
        if image_dir.resolve() != expected_dir.resolve():
            raise ValueError(
                f"Configured {split} images resolve to {image_dir}, "
                f"expected {expected_dir}"
            )
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory was not found: {image_dir}")


def validate_split(split: str) -> None:
    image_dir = DATASET_ROOT / split / "images"
    label_dir = DATASET_ROOT / split / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Create both directories before training: {image_dir} and {label_dir}"
        )

    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels = sorted(label_dir.glob("*.txt"))
    if not images:
        raise ValueError(f"No images found in {image_dir}")

    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems
    if missing_labels or missing_images:
        raise ValueError(
            f"{split} image/label mismatch. Images without labels: "
            f"{sorted(missing_labels)[:5]}; labels without images: "
            f"{sorted(missing_images)[:5]}"
        )

    class_counts = {class_id: 0 for class_id in CLASS_NAMES}
    box_count = 0
    for label_path in labels:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            values = line.split()
            if len(values) != 5:
                raise ValueError(
                    f"{label_path}:{line_number} must contain "
                    "'class x_center y_center width height'."
                )
            try:
                class_value = float(values[0])
                coordinates = [float(value) for value in values[1:]]
            except ValueError as error:
                raise ValueError(
                    f"Non-numeric label at {label_path}:{line_number}"
                ) from error

            if (
                not class_value.is_integer()
                or int(class_value) not in CLASS_NAMES
            ):
                raise ValueError(
                    f"Class ID must be 0 or 1 at {label_path}:{line_number}"
                )
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError(
                    f"Non-finite box coordinate at {label_path}:{line_number}"
                )

            x_center, y_center, width, height = coordinates
            if not (
                0 <= x_center <= 1
                and 0 <= y_center <= 1
                and 0 < width <= 1
                and 0 < height <= 1
                and x_center - width / 2 >= 0
                and x_center + width / 2 <= 1
                and y_center - height / 2 >= 0
                and y_center + height / 2 <= 1
            ):
                raise ValueError(
                    f"Box coordinates must fit within 0..1 at "
                    f"{label_path}:{line_number}"
                )

            class_counts[int(class_value)] += 1
            box_count += 1

    for image_path in images:
        if cv2.imread(str(image_path)) is None:
            raise ValueError(f"Unreadable image: {image_path}")

    print(
        f"{split}: {len(images)} images, {box_count} boxes, "
        f"class counts {class_counts}"
    )


def load_starting_model() -> YOLO:
    if ROAD_MODEL.is_file():
        road_model = YOLO(str(ROAD_MODEL))
        names = road_model.names
        if (
            road_model.task == "detect"
            and names == CLASS_NAMES
        ):
            print(f"Starting from compatible road checkpoint: {ROAD_MODEL}")
            return road_model
        print(
            "The road checkpoint is not a two-class helmet detection model "
            "with the required class names; it will not be modified or used."
        )
    else:
        print(
            f"No road checkpoint found at {ROAD_MODEL}; "
            "starting from pretrained YOLOv8n instead."
        )

    return YOLO("yolov8n.pt")


def print_metrics(split: str, metrics: object) -> None:
    box_metrics = metrics.box
    print(
        f"{split.upper()} metrics: "
        f"Precision={box_metrics.mp:.4f}, "
        f"Recall={box_metrics.mr:.4f}, "
        f"mAP50={box_metrics.map50:.4f}, "
        f"mAP50-95={box_metrics.map:.4f}"
    )
    confusion_matrix = metrics.confusion_matrix.matrix
    print(f"{split.upper()} confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix)


def main() -> None:
    validate_dataset_config()
    for split in ("train", "val", "test"):
        validate_split(split)

    model = load_starting_model()
    print(
        "Training Trial Mode as a preliminary demonstration only; "
        "this 3-epoch CPU model is not production-validated."
    )
    model.train(
        data=str(DATA_YAML),
        epochs=3,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
    )

    test_model_path = RUNS_DIR / RUN_NAME / "weights" / "best.pt"
    if not test_model_path.is_file():
        raise FileNotFoundError(
            f"Training completed without the expected checkpoint: {test_model_path}"
        )

    trained_model = YOLO(str(test_model_path))
    for split in ("val", "test"):
        metrics = trained_model.val(
            data=str(DATA_YAML),
            split=split,
            imgsz=416,
            batch=4,
            device="cpu",
            workers=0,
            plots=True,
            project=str(RUNS_DIR),
            name=f"{RUN_NAME}_{split}_eval",
            exist_ok=True,
        )
        print_metrics(split, metrics)

    print(f"Preliminary Trial Mode model saved to: {test_model_path}")


if __name__ == "__main__":
    main()
