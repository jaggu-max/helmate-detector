from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "balanced_dataset_ready"
SAVE_PATH = ROOT / "runs" / "head_classifier" / "best_head_cls.pt"
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
SEED = 42


def load_samples(split: str) -> list[tuple[Path, int, tuple[float, float, float, float]]]:
    img_dir = DATASET_ROOT / split / "images"
    lbl_dir = DATASET_ROOT / split / "labels"
    samples: list[tuple[Path, int, tuple[float, float, float, float]]] = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file():
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        for line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(v) for v in parts[1:])
            samples.append((img_path, cls_id, (xc, yc, bw, bh)))
    return samples


class HeadCropDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, int, tuple[float, float, float, float]]],
        augment: bool = False,
    ) -> None:
        self.augment = augment
        self.rng = random.Random(SEED)
        # Cache generous 192x192 crops in RAM once to avoid repeated disk I/O per epoch
        self.cached: list[tuple[np.ndarray, int]] = []
        img_cache_path: Path | None = None
        img_cache: np.ndarray | None = None
        for img_path, cls_id, (xc, yc, bw, bh) in samples:
            if img_path != img_cache_path:
                img_cache = cv2.imread(str(img_path))
                img_cache_path = img_path
            if img_cache is None:
                continue
            h, w = img_cache.shape[:2]
            side = max(bw * w * 2.2, bh * h * 2.2, 32.0)
            cx, cy = xc * w, yc * h
            x1 = max(0, int(cx - side / 2))
            y1 = max(0, int(cy - side / 2))
            x2 = min(w, int(cx + side / 2))
            y2 = min(h, int(cy + side / 2))
            crop = img_cache[y1:y2, x1:x2]
            if crop.size == 0:
                crop = img_cache
            crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR)
            self.cached.append((crop, cls_id))

    def __len__(self) -> int:
        return len(self.cached)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        crop, cls_id = self.cached[idx]
        if self.augment:
            # Random sub-crop from 160x160 (simulates head-box jitter at inference)
            ch, cw = crop.shape[:2]
            scale = self.rng.uniform(0.75, 1.0)
            nh, nw = int(ch * scale), int(cw * scale)
            y0 = self.rng.randint(0, ch - nh)
            x0 = self.rng.randint(0, cw - nw)
            out = cv2.resize(crop[y0:y0 + nh, x0:x0 + nw], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            if self.rng.random() < 0.5:
                out = cv2.flip(out, 1)
            alpha = self.rng.uniform(0.85, 1.15)
            beta = self.rng.uniform(-15, 15)
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        else:
            # Center 128x128 crop from 160x160 (equiv to ~1.76x pad_scale)
            out = cv2.resize(crop[16:144, 16:144], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(out).permute(2, 0, 1).float() / 255.0
        return tensor, cls_id


class YoloBackboneClassifier(nn.Module):
    def __init__(self, weights_path: str = "yolov8n.pt") -> None:
        super().__init__()
        yolo = YOLO(weights_path)
        # Layers 0..9 are the CSPDarknet + SPPF backbone outputting 256 channels
        self.backbone = nn.Sequential(*list(yolo.model.model[:10]))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(self.pool(feat))


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float, float, float, list[list[int]]]:
    model.eval()
    conf_mat = [[0, 0], [0, 0]]
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            preds = logits.argmax(dim=1)
            for t, p in zip(y.tolist(), preds.tolist()):
                conf_mat[t][p] += 1
    total = sum(sum(r) for r in conf_mat)
    acc = (conf_mat[0][0] + conf_mat[1][1]) / max(1, total)
    # Macro precision, recall, F1
    ps, rs = [], []
    for c in (0, 1):
        tp = conf_mat[c][c]
        fp = conf_mat[1 - c][c]
        fn = conf_mat[c][1 - c]
        ps.append(tp / max(1, tp + fp))
        rs.append(tp / max(1, tp + fn))
    mp = sum(ps) / 2
    mr = sum(rs) / 2
    f1 = 2 * mp * mr / max(1e-9, mp + mr)
    return acc, mp, mr, f1, conf_mat


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    train_samples = load_samples("train")
    val_samples = load_samples("val")
    test_samples = load_samples("test")
    print(f"Samples -> train: {len(train_samples)}, val: {len(val_samples)}, test: {len(test_samples)}")

    train_loader = DataLoader(HeadCropDataset(train_samples, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(HeadCropDataset(val_samples, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(HeadCropDataset(test_samples, augment=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = YoloBackboneClassifier(str(ROOT / "yolov8n.pt"))
    for p in model.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        val_acc, val_p, val_r, val_f1, _ = evaluate(model, val_loader)
        avg_loss = total_loss / max(1, len(train_samples))
        print(f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_P={val_p:.4f} | val_R={val_r:.4f} | val_F1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({"model_state": model.state_dict(), "img_size": IMG_SIZE, "names": {0: "without_helmet", 1: "with_helmet"}}, SAVE_PATH)

    ckpt = torch.load(SAVE_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    test_acc, test_p, test_r, test_f1, cm = evaluate(model, test_loader)
    print(f"\nBEST HEAD CLASSIFIER on held-out TEST ({len(test_samples)} crops):")
    print(f"  Accuracy={test_acc:.4f}, Precision={test_p:.4f}, Recall={test_r:.4f}, F1={test_f1:.4f}")
    print(f"  Confusion matrix [true 0=without, 1=with]: {cm}")


if __name__ == "__main__":
    main()
