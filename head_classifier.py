from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO


class YoloBackboneClassifier(nn.Module):
    """Lightweight head-crop helmet classifier sharing YOLOv8n's backbone."""

    def __init__(self, weights_path: str = "yolov8n.pt") -> None:
        super().__init__()
        yolo = YOLO(weights_path)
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


def extract_person_head_crop(
    frame: np.ndarray,
    person_box: tuple[float, float, float, float],
    img_size: int = 128,
) -> np.ndarray | None:
    """Extract a context-padded square crop around the person's head/upper shoulders."""
    fh, fw = frame.shape[:2]
    px1, py1, px2, py2 = person_box
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)

    # Head center is roughly top ~18% of person box; pad generously above py1 for helmets
    head_cx = (px1 + px2) * 0.5
    head_cy = py1 + ph * 0.16
    side = max(pw * 0.85, ph * 0.42, 32.0)

    x1 = max(0, int(head_cx - side * 0.5))
    y1 = max(0, int(head_cy - side * 0.55))
    x2 = min(fw, int(head_cx + side * 0.5))
    y2 = min(fh, int(head_cy + side * 0.45))

    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def load_head_classifier(
    checkpoint_path: Path,
    backbone_weights: str = "yolov8n.pt",
) -> tuple[YoloBackboneClassifier, int] | None:
    if not checkpoint_path.is_file():
        return None
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    img_size = int(ckpt.get("img_size", 128))
    model = YoloBackboneClassifier(backbone_weights)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, img_size


def predict_head_crops(
    frame: np.ndarray,
    person_boxes: list[tuple[float, float, float, float]],
    model: YoloBackboneClassifier,
    img_size: int = 128,
) -> list[tuple[int, float] | None]:
    """Return (class_id, probability) per person box: 0=without_helmet, 1=with_helmet."""
    if not person_boxes:
        return []

    tensors: list[torch.Tensor] = []
    valid_indices: list[int] = []
    for idx, box in enumerate(person_boxes):
        rgb = extract_person_head_crop(frame, box, img_size=img_size)
        if rgb is None:
            continue
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        tensors.append(t)
        valid_indices.append(idx)

    results: list[tuple[int, float] | None] = [None] * len(person_boxes)
    if not tensors:
        return results

    batch = torch.stack(tensors, dim=0)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
        for i, orig_idx in enumerate(valid_indices):
            p0 = float(probs[i, 0].item())
            p1 = float(probs[i, 1].item())
            if p1 >= p0:
                results[orig_idx] = (1, p1)
            else:
                results[orig_idx] = (0, p0)
    return results
