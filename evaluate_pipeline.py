from pathlib import Path
import sys

import cv2
from ultralytics import YOLO

import webcam


def eval_end_to_end(dataset_dir: Path) -> None:
    scene = YOLO(str(webcam.SCENE_MODEL_PATH))
    helmet = YOLO(str(webcam.ROAD_HELMET_MODEL_PATH))

    imgs = sorted((dataset_dir / "test" / "images").glob("*"))
    total_gt_matched = 0
    counts = {"with_helmet": 0, "without_helmet": 0, "unknown": 0}
    correct = 0
    classified_cnt = 0
    cm = [[0, 0], [0, 0]]  # [true 0=wo, 1=wi][pred]

    for p in imgs:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        fh, fw = frame.shape[:2]
        lbl_p = dataset_dir / "test" / "labels" / f"{p.stem}.txt"
        gts = []
        for line in lbl_p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            c, xc, yc, bw, bh = map(float, line.split())
            gts.append((int(c), ((xc - bw / 2) * fw, (yc - bh / 2) * fh, (xc + bw / 2) * fw, (yc + bh / 2) * fh)))

        s_res = scene.predict(frame, conf=webcam.SCENE_CONFIDENCE, classes=[0], imgsz=webcam.INFERENCE_SIZE, verbose=False)[0]
        people = [(tuple(float(v) for v in b.xyxy[0].tolist()), float(b.conf[0])) for b in s_res.boxes]
        res = webcam.classify_people(frame, people, helmet, 0, 1)

        for (px1, py1, px2, py2), _, st, _ in res:
            pw, ph = px2 - px1, py2 - py1
            hx1, hy1 = px1 - 0.15 * pw, py1 - 0.20 * ph
            hx2, hy2 = px2 + 0.15 * pw, py1 + 0.50 * ph
            gt_match = None
            for gc, gbox in gts:
                gcx, gcy = (gbox[0] + gbox[2]) / 2, (gbox[1] + gbox[3]) / 2
                if hx1 <= gcx <= hx2 and hy1 <= gcy <= hy2:
                    gt_match = gc
                    break
            if gt_match is None:
                continue
            total_gt_matched += 1
            counts[st] += 1
            if st != "unknown":
                classified_cnt += 1
                pred = 1 if st == "with_helmet" else 0
                cm[gt_match][pred] += 1
                if pred == gt_match:
                    correct += 1

    print(f"Total GT-matched people: {total_gt_matched}")
    print(f"Status counts: {counts} (Unknown rate: {counts['unknown'] / max(1, total_gt_matched) * 100:.1f}%)")
    print(f"Accuracy on classified: {correct}/{classified_cnt} ({correct / max(1, classified_cnt) * 100:.2f}%)")
    print(f"Overall accuracy (unknown=wrong): {correct}/{total_gt_matched} ({correct / max(1, total_gt_matched) * 100:.2f}%)")
    print(f"Confusion matrix [true 0=without, 1=with][pred]: {cm}")

    # Macro P, R, F1 on classified
    ps, rs = [], []
    for c in (0, 1):
        tp = cm[c][c]
        fp = cm[1 - c][c]
        fn = cm[c][1 - c]
        ps.append(tp / max(1, tp + fp))
        rs.append(tp / max(1, tp + fn))
    mp, mr = sum(ps) / 2, sum(rs) / 2
    f1 = 2 * mp * mr / max(1e-9, mp + mr)
    print(f"Classified Macro Precision={mp:.4f}, Recall={mr:.4f}, F1={f1:.4f}")


if __name__ == "__main__":
    eval_end_to_end(Path("trial_dataset_ready"))
