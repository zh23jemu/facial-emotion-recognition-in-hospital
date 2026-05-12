from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

import cv2
from PIL import Image

from hospital_emotion_recognition.alerts.notifier import AlertDispatcher
from hospital_emotion_recognition.alerts.risk import estimate_intensity, judge_risk, now_iso
from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.inference.predictor import EmotionPredictor
from hospital_emotion_recognition.storage.database import EmotionEvent, EventStore


def _haar_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
    return detector


def detect_faces(frame, detector: cv2.CascadeClassifier) -> Iterator[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    for x, y, w, h in faces:
        yield int(x), int(y), int(w), int(h)


def crop_face(frame, box: tuple[int, int, int, int], padding: float = 0.18) -> Image.Image:
    x, y, w, h = box
    height, width = frame.shape[:2]
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def run_camera(config_path: str = "configs/default.yaml", location: str = "outpatient_waiting_area") -> None:
    config = load_config(config_path)
    checkpoint = Path(config.inference.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Train a model first.")

    predictor = EmotionPredictor(checkpoint, model_name=config.inference.model_name)
    store = EventStore(config.alerts.sqlite_path, config.alerts.csv_dir)
    dispatcher = AlertDispatcher(
        store=store,
        cooldown_seconds=config.alerts.cooldown_seconds,
        enable_sms=config.alerts.enable_sms,
        enable_app_push=config.alerts.enable_app_push,
    )

    capture = cv2.VideoCapture(config.inference.camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera index {config.inference.camera_index}")

    detector = _haar_detector()
    previous_confidence: dict[str, float] = {}
    print("Press q to exit realtime recognition.")
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        for index, box in enumerate(detect_faces(frame, detector)):
            person_id = f"face_{index}"
            face_image = crop_face(frame, box, padding=config.dataset.crop_padding)
            prediction = predictor.predict_pil(face_image)
            confidence = float(prediction["confidence"])
            raw_emotion = str(prediction["raw_emotion"])
            hospital_emotion = str(prediction["hospital_emotion"])
            intensity = estimate_intensity(confidence, hospital_emotion, previous_confidence.get(person_id))
            previous_confidence[person_id] = confidence
            risk = judge_risk(
                hospital_emotion,
                intensity=intensity,
                medium_threshold=config.alerts.medium_threshold,
                high_threshold=config.alerts.high_threshold,
                warning_emotions=config.alerts.warning_emotions,
            )

            x, y, w, h = box
            color = (0, 200, 0) if risk.risk_level == "low" else (0, 180, 255) if risk.risk_level == "medium" else (0, 0, 255)
            label = f"{hospital_emotion}/{raw_emotion} {intensity} {risk.risk_level}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

            event = EmotionEvent(
                timestamp=now_iso(),
                location=location,
                person_id=person_id,
                raw_emotion=raw_emotion,
                hospital_emotion=hospital_emotion,
                confidence=round(confidence, 4),
                intensity=intensity,
                risk_level=risk.risk_level,
                alert_sent=risk.should_alert,
                message=f"{location} {person_id}: {hospital_emotion}({raw_emotion}) intensity={intensity}, risk={risk.risk_level}",
            )
            dispatcher.dispatch(event)

        cv2.imshow("Hospital Emotion Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run realtime facial emotion recognition.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--location", default="outpatient_waiting_area")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_camera(args.config, args.location)


if __name__ == "__main__":
    main()
