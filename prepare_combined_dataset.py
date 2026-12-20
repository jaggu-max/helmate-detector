from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
TRIAL_DATASET = ROOT / "trial_dataset_ready"
VOC_DIR = ROOT / "VOC2028" / "VOC2028"
DEST = ROOT / "combined_dataset_ready"

VOC_CLASS_MAP = {
    "person": 0,  # without_helmet
    "hat": 1,     # with_helmet
}
MAX_VOC_TRAIN = 1000
MAX_VOC_VAL = 200
RANDOM_SEED = 42


def copy_trial_split(split: str) -> tuple[int, int]:
    src_images = TRIAL_DATASET / split / "images"
    src_labels = TRIAL_DATASET / split / "labels"
    dst_images = DEST / split / "images"
    dst_labels = DEST / split / "labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    images = 0
    boxes = 0
    for img_path in sorted(src_images.iterdir()):
        if not img_path.is_file():
            continue
        lbl_path = src_labels / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        shutil.copy2(img_path, dst_images / img_path.name)
        shutil.copy2(lbl_path, dst_labels / lbl_path.name)
        lines = [line for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        images += 1
        boxes += len(lines)
    return images, boxes


def parse_voc_annotation(xml_path: Path) -> tuple[list[str], bool, bool]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        return [], False, False
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return [], False, False

    lines: list[str] = []
    has_no_helmet = False
    has_helmet = False
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in VOC_CLASS_MAP:
            continue
        class_id = VOC_CLASS_MAP[name]
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = max(0.0, min(width, float(bndbox.findtext("xmin", "0"))))
        ymin = max(0.0, min(height, float(bndbox.findtext("ymin", "0"))))
        xmax = max(0.0, min(width, float(bndbox.findtext("xmax", "0"))))
        ymax = max(0.0, min(height, float(bndbox.findtext("ymax", "0"))))
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        if bw <= 0 or bh <= 0:
            continue
        xc = ((xmin + xmax) / 2.0) / width
        yc = ((ymin + ymax) / 2.0) / height
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if class_id == 0:
            has_no_helmet = True
        else:
            has_helmet = True
    return lines, has_no_helmet, has_helmet


def add_voc_samples() -> tuple[int, int, int, int]:
    ann_dir = VOC_DIR / "Annotations"
    img_dir = VOC_DIR / "JPEGImages"
    if not ann_dir.is_dir() or not img_dir.is_dir():
        raise FileNotFoundError(f"VOC2028 folders not found in {VOC_DIR}")

    with_no_helmet: list[tuple[Path, Path, list[str]]] = []
    helmet_only: list[tuple[Path, Path, list[str]]] = []

    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_path = img_dir / f"{xml_path.stem}.jpg"
        if not img_path.is_file():
            continue
        lines, has_no_helmet, _ = parse_voc_annotation(xml_path)
        if not lines:
            continue
        if has_no_helmet:
            with_no_helmet.append((img_path, xml_path, lines))
        else:
            helmet_only.append((img_path, xml_path, lines))

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(with_no_helmet)
    rng.shuffle(helmet_only)

    total_needed = MAX_VOC_TRAIN + MAX_VOC_VAL
    half = total_needed // 2
    selected = with_no_helmet[:half] + helmet_only[: total_needed - len(with_no_helmet[:half])]
    rng.shuffle(selected)

    train_samples = selected[:MAX_VOC_TRAIN]
    val_samples = selected[MAX_VOC_TRAIN : MAX_VOC_TRAIN + MAX_VOC_VAL]

    def write_samples(split: str, samples: list[tuple[Path, Path, list[str]]]) -> tuple[int, int]:
        dst_images = DEST / split / "images"
        dst_labels = DEST / split / "labels"
        box_count = 0
        for img_path, _, lines in samples:
            out_name = f"voc_{img_path.name}"
            shutil.copy2(img_path, dst_images / out_name)
            (dst_labels / f"voc_{img_path.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            box_count += len(lines)
        return len(samples), box_count

    tr_imgs, tr_boxes = write_samples("train", train_samples)
    va_imgs, va_boxes = write_samples("val", val_samples)
    return tr_imgs, tr_boxes, va_imgs, va_boxes


def main() -> None:
    if DEST.exists():
        shutil.rmtree(DEST)

    tr_i, tr_b = copy_trial_split("train")
    va_i, va_b = copy_trial_split("val")
    te_i, te_b = copy_trial_split("test")
    v_tr_i, v_tr_b, v_va_i, v_va_b = add_voc_samples()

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

    print(f"Combined train: {tr_i + v_tr_i} images, {tr_b + v_tr_b} boxes")
    print(f"Combined val:   {va_i + v_va_i} images, {va_b + v_va_b} boxes")
    print(f"Combined test:  {te_i} images, {te_b} boxes")


if __name__ == "__main__":
    main()
