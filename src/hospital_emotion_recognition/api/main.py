from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from hospital_emotion_recognition.alerts.risk import estimate_intensity, judge_risk, now_iso
from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.inference.predictor import EmotionPredictor
from hospital_emotion_recognition.storage.database import EmotionEvent, EventStore


class PredictionResponse(BaseModel):
    raw_emotion: str
    hospital_emotion: str
    confidence: float
    intensity: int
    risk_level: str
    should_alert: bool
    probabilities: dict[str, float]


def create_app(config_path: str = "configs/default.yaml") -> FastAPI:
    config = load_config(config_path)
    store = EventStore(config.alerts.sqlite_path, config.alerts.csv_dir)
    predictor: EmotionPredictor | None = None
    checkpoint = Path(config.inference.checkpoint)
    if checkpoint.exists():
        predictor = EmotionPredictor(checkpoint)

    app = FastAPI(title="Hospital Emotion Recognition API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_loaded": predictor is not None}

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: UploadFile = File(...), location: str = "api_upload", person_id: str = "unknown") -> PredictionResponse:
        if predictor is None:
            raise HTTPException(status_code=503, detail=f"Model checkpoint not found: {checkpoint}")
        content = await file.read()
        try:
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image file") from exc

        prediction = predictor.predict_pil(image)
        confidence = float(prediction["confidence"])
        hospital_emotion = str(prediction["hospital_emotion"])
        intensity = estimate_intensity(confidence, hospital_emotion)
        risk = judge_risk(
            hospital_emotion,
            intensity=intensity,
            medium_threshold=config.alerts.medium_threshold,
            high_threshold=config.alerts.high_threshold,
            warning_emotions=config.alerts.warning_emotions,
        )
        event = EmotionEvent(
            timestamp=now_iso(),
            location=location,
            person_id=person_id,
            raw_emotion=str(prediction["raw_emotion"]),
            hospital_emotion=hospital_emotion,
            confidence=round(confidence, 4),
            intensity=intensity,
            risk_level=risk.risk_level,
            alert_sent=risk.should_alert,
            message=f"{location} {person_id}: {hospital_emotion} intensity={intensity}, risk={risk.risk_level}",
        )
        store.insert_event(event)
        return PredictionResponse(
            raw_emotion=event.raw_emotion,
            hospital_emotion=event.hospital_emotion,
            confidence=event.confidence,
            intensity=event.intensity,
            risk_level=event.risk_level,
            should_alert=event.alert_sent,
            probabilities=prediction["probabilities"],
        )

    @app.get("/events")
    def events(limit: int = 100) -> list[dict[str, object]]:
        return store.recent_events(limit=limit)

    @app.get("/events/export")
    def export_events() -> FileResponse:
        output_path = store.export_csv()
        return FileResponse(output_path, filename=output_path.name, media_type="text/csv")

    return app


app = create_app()
