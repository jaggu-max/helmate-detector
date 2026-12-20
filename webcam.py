from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

import head_classifier


ROOT = Path(__file__).resolve().parent
ROAD_HELMET_MODEL_PATH = (
    ROOT / "runs" / "detect" / "helmet_detection" / "weights" / "best.pt"
)
TEST_HELMET_MODEL_PATH = (
    ROOT / "runs" / "detect" / "test_helmet_detection" / "weights" / "best.pt"
)
HEAD_CLASSIFIER_PATH = ROOT / "runs" / "head_classifier" / "best_head_cls.pt"
SCENE_MODEL_PATH = ROOT / "yolov8n.pt"
WINDOW_NAME = "YOLOv8 Helmet Detection"
HELMET_CONFIDENCE = 0.45
HEAD_CLS_CONFIDENCE = 0.65
DETECTOR_STRONG_CONFIDENCE = 0.45
CLOSEUP_PERSON_HEIGHT_RATIO = 0.45
CLOSEUP_SCALE = 0.25
SCENE_CONFIDENCE = 0.25
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFERENCE_SIZE = 416

_HEAD_CLS_CACHE: tuple[head_classifier.YoloBackboneClassifier, int] | None | bool = False

Person = tuple[tuple[float, float, float, float], float]
Detection = tuple[tuple[float, float, float, float], int, float]
ClassifiedPerson = tuple[
    tuple[float, float, float, float], float, str, float | None
]


def class_id_for_name(model: YOLO, expected_name: str) -> int:
    for class_id, class_name in model.names.items():
        if class_name == expected_name:
            return int(class_id)
    raise ValueError(f"Model {model} does not contain class '{expected_name}'.")


def choose_mode(status_message: str | None = None) -> str | None:
    menu_name = "Helmet Detection - Choose Mode"
    choice: dict[str, str | None] = {"mode": None}

    def handle_click(event: int, x: int, y: int, *_args: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or not 200 <= y <= 370:
            return
        if 50 <= x <= 430:
            choice["mode"] = "test"
        elif 470 <= x <= 850:
            choice["mode"] = "road"

    cv2.namedWindow(menu_name)
    cv2.setMouseCallback(menu_name, handle_click)
    try:
        while choice["mode"] is None:
            screen = np.zeros((520, 900, 3), dtype=np.uint8)
            cv2.putText(
                screen, "YOLOv8 Helmet Detection", (205, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2
            )
            cv2.rectangle(screen, (50, 200), (430, 370), (70, 70, 70), -1)
            cv2.rectangle(screen, (470, 200), (850, 370), (70, 70, 70), -1)
            cv2.putText(
                screen, "TEST MODE", (145, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 220, 255), 2
            )
            cv2.putText(
                screen, "All people", (155, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                screen, "REAL-WORLD MODE", (505, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2
            )
            cv2.putText(
                screen, "Bicycle/motorcycle riders", (505, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            cv2.putText(
                screen, "Press 1 or 2 to select, Q to quit", (260, 440),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2
            )
            cv2.putText(
                screen, "Trial model is a preliminary demonstration",
                (250, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 180, 180), 1
            )
            if status_message:
                cv2.putText(
                    screen, status_message,
                    (50, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 120, 255), 2
                )
            cv2.imshow(menu_name, screen)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("1"):
                choice["mode"] = "test"
            elif key == ord("2"):
                choice["mode"] = "road"
            elif key in (ord("q"), ord("Q"), 27):
                return None
            elif cv2.getWindowProperty(menu_name, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return choice["mode"]
    finally:
        cv2.destroyWindow(menu_name)


def box_center_in_head(
    detection_box: tuple[float, float, float, float],
    person_box: tuple[float, float, float, float],
) -> bool:
    px1, py1, px2, py2 = person_box
    dx1, dy1, dx2, dy2 = detection_box
    person_width = max(0.0, px2 - px1)
    person_height = max(0.0, py2 - py1)
    if person_width == 0 or person_height == 0:
        return False

    center_x = (dx1 + dx2) / 2
    center_y = (dy1 + dy2) / 2
    head_left = px1 - person_width * 0.15
    head_right = px2 + person_width * 0.15
    head_top = py1 - person_height * 0.20
    head_bottom = py1 + person_height * 0.50
    return head_left <= center_x <= head_right and head_top <= center_y <= head_bottom


def predict_scaled_detections(
    frame: np.ndarray,
    helmet_model: YOLO,
    without_helmet_id: int,
    with_helmet_id: int,
    scale: float = 1.0,
) -> list[Detection]:
    frame_h, frame_w = frame.shape[:2]
    if scale == 1.0:
        source = frame
        offset_x, offset_y = 0.0, 0.0
    else:
        scaled_w = max(1, int(frame_w * scale))
        scaled_h = max(1, int(frame_h * scale))
        resized = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
        source = np.full((frame_h, frame_w, 3), 114, dtype=np.uint8)
        offset_x = (frame_w - scaled_w) // 2
        offset_y = (frame_h - scaled_h) // 2
        source[offset_y:offset_y + scaled_h, offset_x:offset_x + scaled_w] = resized

    result = helmet_model.predict(
        source=source,
        conf=HELMET_CONFIDENCE,
        imgsz=INFERENCE_SIZE,
        verbose=False,
    )[0]
    detections: list[Detection] = []
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        if class_id not in (without_helmet_id, with_helmet_id):
            raise ValueError(f"Unexpected helmet class ID: {class_id}")
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        if scale != 1.0:
            x1 = (x1 - offset_x) / scale
            y1 = (y1 - offset_y) / scale
            x2 = (x2 - offset_x) / scale
            y2 = (y2 - offset_y) / scale
        confidence = float(box.conf[0].item())
        detections.append(((x1, y1, x2, y2), class_id, confidence))
    return detections


def assign_detections_to_people(
    detections: list[Detection],
    people: list[Person],
    candidate_indices: list[int],
    assigned: list[list[tuple[int, float]]],
) -> None:
    for detection_box, class_id, confidence in detections:
        matching_people = [
            index for index in candidate_indices
            if box_center_in_head(detection_box, people[index][0])
        ]
        if not matching_people:
            continue

        dx1, dy1, dx2, dy2 = detection_box
        detection_center_x = (dx1 + dx2) / 2
        detection_center_y = (dy1 + dy2) / 2

        def distance_from_head(index: int) -> float:
            px1, py1, px2, py2 = people[index][0]
            head_center_x = (px1 + px2) / 2
            head_center_y = py1 + max(1.0, (py2 - py1) * 0.225)
            width = max(1.0, px2 - px1)
            height = max(1.0, (py2 - py1) * 0.45)
            return (
                ((detection_center_x - head_center_x) / width) ** 2
                + ((detection_center_y - head_center_y) / height) ** 2
            )

        selected_person = min(matching_people, key=distance_from_head)
        assigned[selected_person].append((class_id, confidence))


def _get_head_classifier() -> tuple[head_classifier.YoloBackboneClassifier, int] | None:
    global _HEAD_CLS_CACHE
    if _HEAD_CLS_CACHE is False:
        backbone = str(SCENE_MODEL_PATH) if SCENE_MODEL_PATH.is_file() else "yolov8n.pt"
        _HEAD_CLS_CACHE = head_classifier.load_head_classifier(HEAD_CLASSIFIER_PATH, backbone)
    return _HEAD_CLS_CACHE if isinstance(_HEAD_CLS_CACHE, tuple) else None


def classify_people(
    frame: np.ndarray,
    people: list[Person],
    helmet_model: YOLO,
    without_helmet_id: int,
    with_helmet_id: int,
) -> list[ClassifiedPerson]:
    if not people:
        return []

    fh, _fw = frame.shape[:2]
    closeup_indices: list[int] = []
    regular_indices: list[int] = []
    for idx, (person_box, _) in enumerate(people):
        if (person_box[3] - person_box[1]) / max(1, fh) >= CLOSEUP_PERSON_HEIGHT_RATIO:
            closeup_indices.append(idx)
        else:
            regular_indices.append(idx)

    assigned: list[list[tuple[int, float]]] = [[] for _ in people]
    if regular_indices:
        regular_detections = predict_scaled_detections(
            frame, helmet_model, without_helmet_id, with_helmet_id, scale=1.0
        )
        assign_detections_to_people(regular_detections, people, regular_indices, assigned)
    if closeup_indices:
        closeup_detections = predict_scaled_detections(
            frame, helmet_model, without_helmet_id, with_helmet_id, scale=CLOSEUP_SCALE
        )
        assign_detections_to_people(closeup_detections, people, closeup_indices, assigned)

    # Stage 2: Dedicated head-crop classifier for missed or low-confidence heads
    head_cls_bundle = _get_head_classifier()
    head_cls_preds: list[tuple[int, float] | None] = [None] * len(people)
    if head_cls_bundle is not None:
        cls_model, cls_size = head_cls_bundle
        head_cls_preds = head_classifier.predict_head_crops(
            frame, [p[0] for p in people], cls_model, img_size=cls_size
        )

    classified: list[ClassifiedPerson] = []
    for (person_box, person_confidence), person_detections, cls_pred in zip(
        people, assigned, head_cls_preds
    ):
        det_best: tuple[int, float] | None = None
        if person_detections:
            det_best = max(person_detections, key=lambda item: item[1])

        cls_mapped: tuple[int, float] | None = None
        if cls_pred is not None:
            raw_cls_id, cls_prob = cls_pred
            mapped_id = with_helmet_id if raw_cls_id == 1 else without_helmet_id
            cls_mapped = (mapped_id, cls_prob)

        chosen_id: int | None = None
        chosen_conf: float | None = None

        if det_best is not None:
            det_id, det_conf = det_best
            if det_conf >= 0.35:
                chosen_id, chosen_conf = det_id, det_conf
            elif cls_mapped is None or cls_mapped[0] == det_id or cls_mapped[1] < 0.70:
                chosen_id, chosen_conf = det_id, det_conf
            elif cls_mapped[1] >= 0.85 and det_conf < 0.28:
                chosen_id, chosen_conf = cls_mapped
            else:
                chosen_id = None  # Genuinely ambiguous
        elif cls_mapped is not None and cls_mapped[1] >= HEAD_CLS_CONFIDENCE:
            chosen_id, chosen_conf = cls_mapped

        if chosen_id is None:
            classified.append((person_box, person_confidence, "unknown", None))
        else:
            status = "with_helmet" if chosen_id == with_helmet_id else "without_helmet"
            classified.append((person_box, person_confidence, status, chosen_conf))

    return classified


def draw_detections(
    frame: np.ndarray,
    classified_people: list[ClassifiedPerson],
    mode: str,
) -> np.ndarray:
    counts = {"with_helmet": 0, "without_helmet": 0, "unknown": 0}
    colors = {
        "with_helmet": (0, 200, 0),
        "without_helmet": (0, 0, 255),
        "unknown": (0, 200, 255),
    }
    labels = {
        "with_helmet": "With Helmet",
        "without_helmet": "Without Helmet",
        "unknown": "Helmet Status Unknown",
    }
    for person_box, person_confidence, status, helmet_confidence in classified_people:
        counts[status] += 1
        x1, y1, x2, y2 = (int(value) for value in person_box)
        color = colors[status]
        score = (
            f"{helmet_confidence:.2f}"
            if helmet_confidence is not None
            else f"person {person_confidence:.2f}"
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, f"{labels[status]} {score}", (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

    mode_label = "TEST MODE - ALL PEOPLE" if mode == "test" else "REAL-WORLD MODE - RIDERS"
    cv2.putText(
        frame, mode_label, (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2
    )
    cv2.putText(
        frame, f"With Helmet: {counts['with_helmet']}", (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["with_helmet"], 2
    )
    cv2.putText(
        frame, f"Without Helmet: {counts['without_helmet']}", (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["without_helmet"], 2
    )
    cv2.putText(
        frame, f"Unknown: {counts['unknown']}", (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["unknown"], 2
    )

    if mode == "road" and counts["without_helmet"] > 0:
        cv2.putText(
            frame, "WARNING: RIDER WITHOUT HELMET", (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, colors["without_helmet"], 2
        )

    cv2.putText(
        frame, "M: mode menu  Q: quit", (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
    )
    return frame


def run_webcam(
    mode: str,
    helmet_model: YOLO,
    scene_model: YOLO,
    person_id: int,
    bicycle_id: int,
    motorcycle_id: int,
    without_helmet_id: int,
    with_helmet_id: int,
) -> bool:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Cannot open webcam 0. Check that it is connected and not being used "
            "by another application."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    scene_class_ids = (
        [person_id] if mode == "test"
        else [person_id, bicycle_id, motorcycle_id]
    )
    fps = 0.0
    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = cap.read()
            if not success:
                raise RuntimeError("Webcam stopped returning frames.")

            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(
                    frame,
                    (FRAME_WIDTH, FRAME_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )

            scene_result = scene_model.predict(
                source=frame,
                conf=SCENE_CONFIDENCE,
                classes=scene_class_ids,
                imgsz=INFERENCE_SIZE,
                verbose=False,
            )[0]
            people: list[Person] = []
            vehicle_boxes: list[tuple[float, float, float, float]] = []
            for detection in scene_result.boxes:
                class_id = int(detection.cls[0].item())
                box = tuple(float(value) for value in detection.xyxy[0].tolist())
                confidence = float(detection.conf[0].item())
                if class_id == person_id:
                    people.append((box, confidence))
                elif class_id in (bicycle_id, motorcycle_id):
                    vehicle_boxes.append(box)

            if mode == "road":
                people = [
                    person for person in people
                    if is_rider(person[0], vehicle_boxes)
                ]

            classified_people = classify_people(
                frame,
                people,
                helmet_model,
                without_helmet_id,
                with_helmet_id,
            )
            annotated = draw_detections(frame, classified_people, mode)
            elapsed = time.perf_counter() - frame_start
            current_fps = 1.0 / max(elapsed, 1e-6)
            fps = current_fps if fps == 0.0 else 0.9 * fps + 0.1 * current_fps
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (20, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return False
            if key in (ord("m"), ord("M")):
                return True
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                return False
    finally:
        cap.release()
        cv2.destroyAllWindows()


def box_intersection_over_person(
    person_box: tuple[float, float, float, float],
    vehicle_box: tuple[float, float, float, float],
) -> float:
    px1, py1, px2, py2 = person_box
    vx1, vy1, vx2, vy2 = vehicle_box
    intersection_width = max(0.0, min(px2, vx2) - max(px1, vx1))
    intersection_height = max(0.0, min(py2, vy2) - max(py1, vy1))
    intersection_area = intersection_width * intersection_height
    person_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    return intersection_area / person_area if person_area else 0.0


def is_rider(
    person_box: tuple[float, float, float, float],
    vehicle_boxes: list[tuple[float, float, float, float]],
) -> bool:
    px1, py1, px2, py2 = person_box
    person_height = py2 - py1
    person_center_x = (px1 + px2) / 2

    for vehicle_box in vehicle_boxes:
        vx1, vy1, vx2, vy2 = vehicle_box
        vehicle_width = vx2 - vx1
        expanded_left = vx1 - vehicle_width * 0.2
        expanded_right = vx2 + vehicle_width * 0.2
        vertically_overlaps = py2 >= vy1 and py1 <= vy2 + person_height * 0.35
        overlaps_vehicle = box_intersection_over_person(person_box, vehicle_box) >= 0.05
        center_over_vehicle = expanded_left <= person_center_x <= expanded_right

        if vertically_overlaps and (overlaps_vehicle or center_over_vehicle):
            return True

    return False


def main() -> None:
    try:
        scene_model_source = (
            str(SCENE_MODEL_PATH) if SCENE_MODEL_PATH.is_file() else "yolov8n.pt"
        )
        scene_model = YOLO(scene_model_source)
    except Exception as error:
        raise RuntimeError(
            f"Unable to load the person/vehicle detector at {SCENE_MODEL_PATH}"
        ) from error

    person_id = class_id_for_name(scene_model, "person")
    bicycle_id = class_id_for_name(scene_model, "bicycle")
    motorcycle_id = class_id_for_name(scene_model, "motorcycle")
    helmet_models: dict[str, tuple[YOLO, int, int]] = {}
    status_message: str | None = None

    while True:
        mode = choose_mode(status_message)
        status_message = None
        if mode is None:
            break
        model_path = (
            TEST_HELMET_MODEL_PATH if mode == "test" else ROAD_HELMET_MODEL_PATH
        )
        if not model_path.is_file():
            status_message = f"{mode.upper()} model not found: {model_path.name}"
            print(f"{mode.upper()} model was not found: {model_path}")
            continue

        if mode not in helmet_models:
            helmet_model = YOLO(str(model_path))
            helmet_models[mode] = (
                helmet_model,
                class_id_for_name(helmet_model, "without_helmet"),
                class_id_for_name(helmet_model, "with_helmet"),
            )
        helmet_model, without_helmet_id, with_helmet_id = helmet_models[mode]

        try:
            return_to_menu = run_webcam(
                mode,
                helmet_model,
                scene_model,
                person_id,
                bicycle_id,
                motorcycle_id,
                without_helmet_id,
                with_helmet_id,
            )
        except RuntimeError as error:
            print(f"Webcam error in {mode.upper()} mode: {error}")
            break
        if not return_to_menu:
            break


if __name__ == "__main__":
    main()
