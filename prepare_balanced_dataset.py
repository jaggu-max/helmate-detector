from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
TRIAL_DATASET = ROOT / "trial_dataset_ready"
VOC_DIR = ROOT / "VOC2028" / "VOC2028"
DEST = ROOT / "balanced_dataset_ready"

VOC_CLASS_MAP = {
    "person": 0,  # without_helmet
    "hat": 1,     # with_helmet
}
TARGET_VOC_HAT_BOXES_TRAIN = 1500
TARGET_VOC_PERSON_BOXES_TRAIN = 1500
TARGET_VOC_HAT_BOXES_VAL = 350
TARGET_VOC_PERSON_BOXES_VAL = 350
MIN_BOX_SIZE = 0.005
RANDOM_SEED = 42


def clean_yolo_lines(raw_lines: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for line in raw_lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = (float(v) for v in parts[1:])
        if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
            continue
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = min(1.0, bw)
        bh = min(1.0, bh)
        key = f"{cls_id} {xc:.5f} {yc:.5f} {bw:.5f} {bh:.5f}"
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return cleaned


def copy_trial_split(split: str) -> tuple[int, dict[int, int]]:
    src_images = TRIAL_DATASET / split / "images"
    src_labels = TRIAL_DATASET / split / "labels"
    dst_images = DEST / split / "images"
    dst_labels = DEST / split / "labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    images = 0
    counts = {0: 0, 1: 0}
    for img_path in sorted(src_images.iterdir()):
        if not img_path.is_file():
            continue
        lbl_path = src_labels / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        lines = clean_yolo_lines(
            lbl_path.read_text(encoding="utf-8-sig").splitlines()
        )
        if not lines:
            continue
        shutil.copy2(img_path, dst_images / img_path.name)
        (dst_labels / lbl_path.name).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        images += 1
        for ln in lines:
            counts[int(ln.split()[0])] += 1
    return images, counts


def parse_voc_annotation(xml_path: Path) -> tuple[list[str], int, int]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        return [], 0, 0
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        return [], 0, 0

    lines: list[str] = []
    n_wo = 0
    n_wi = 0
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
        if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
            continue
        xc = ((xmin + xmax) / 2.0) / width
        yc = ((ymin + ymax) / 2.0) / height
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if class_id == 0:
            n_wo += 1
        else:
            n_wi += 1
    return lines, n_wo, n_wi


def add_balanced_voc_samples() -> tuple[dict[str, int], dict[str, dict[int, int]]]:
    ann_dir = VOC_DIR / "Annotations"
    img_dir = VOC_DIR / "JPEGImages"
    if not ann_dir.is_dir() or not img_dir.is_dir():
        return {"train": 0, "val": 0}, {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}}

    # Prefer images with moderate box counts (1..12) to avoid huge crowd scenes skewing class balance
    hat_imgs: list[tuple[Path, list[str], int, int]] = []
    wo_imgs: list[tuple[Path, list[str], int, int]] = []

    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_path = img_dir / f"{xml_path.stem}.jpg"
        if not img_path.is_file():
            continue
        lines, n_wo, n_wi = parse_voc_annotation(xml_path)
        if not lines or (n_wo + n_wi) > 12:
            continue
        if n_wi > 0 and n_wo == 0:
            hat_imgs.append((img_path, lines, n_wo, n_wi))
        elif n_wo > 0 and n_wi <= n_wo:
            wo_imgs.append((img_path, lines, n_wo, n_wi))

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(hat_imgs)
    rng.shuffle(wo_imgs)

    def select_for_split(
        hat_pool: list[tuple[Path, list[str], int, int]],
        wo_pool: list[tuple[Path, list[str], int, int]],
        target_wi: int,
        target_wo: int,
    ) -> tuple[list[tuple[Path, list[str]]], int, int]:
        chosen: list[tuple[Path, list[str]]] = []
        wi_count, wo_count = 0, 0
        while hat_pool and wi_count < target_wi:
            img_p, lines, n_wo, n_wi = hat_pool.pop()
            chosen.append((img_p, lines))
            wi_count += n_wi
            wo_count += n_wo
        while wo_pool and wo_count < target_wo:
            img_p, lines, n_wo, n_wi = wo_pool.pop()
            chosen.append((img_p, lines))
            wi_count += n_wi
            wo_count += n_wo
        return chosen, hat_pool, wo_pool

    tr_samples, hat_rem, wo_rem = select_for_split(
        hat_imgs, wo_imgs, TARGET_VOC_HAT_BOXES_TRAIN, TARGET_VOC_PERSON_BOXES_TRAIN
    )
    va_samples, _, _ = select_for_split(
        hat_rem, wo_rem, TARGET_VOC_HAT_BOXES_VAL, TARGET_VOC_PERSON_BOXES_VAL
    )

    img_counts: dict[str, int] = {}
    box_counts: dict[str, dict[int, int]] = {}
    for split, samples in [("train", tr_samples), ("val", va_samples)]:
        dst_images = DEST / split / "images"
        dst_labels = DEST / split / "labels"
        counts = {0: 0, 1: 0}
        for img_path, lines in samples:
            shutil.copy2(img_path, dst_images / f"voc_{img_path.name}")
            (dst_labels / f"voc_{img_path.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            for ln in lines:
                counts[int(ln.split()[0])] += 1
        img_counts[split] = len(samples)
        box_counts[split] = counts

    return img_counts, box_counts


def main() -> None:
    if DEST.exists():
        shutil.rmtree(DEST)

    tr_i, tr_c = copy_trial_split("train")
    va_i, va_c = copy_trial_split("val")
    te_i, te_c = copy_trial_split("test")
    v_imgs, v_boxes = add_balanced_voc_samples()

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

    print(f"Train: {tr_i + v_imgs['train']} imgs, without_helmet={tr_c[0] + v_boxes['train'][0]}, with_helmet={tr_c[1] + v_boxes['train'][1]}")
    print(f"Val:   {va_i + v_imgs['val']} imgs, without_helmet={va_c[0] + v_boxes['val'][0]}, with_helmet={va_c[1] + v_boxes['val'][1]}")
    print(f"Test:  {te_i} imgs, without_helmet={te_c[0]}, with_helmet={te_c[1]}")


if __name__ == "__main__":
    main()
