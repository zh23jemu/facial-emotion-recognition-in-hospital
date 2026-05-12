from __future__ import annotations

import csv
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from hospital_emotion_recognition.utils import ensure_dir


@dataclass
class EmotionEvent:
    timestamp: str
    location: str
    person_id: str
    raw_emotion: str
    hospital_emotion: str
    confidence: float
    intensity: int
    risk_level: str
    alert_sent: bool
    message: str


class EventStore:
    def __init__(self, sqlite_path: str | Path, csv_dir: str | Path) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.csv_dir = Path(csv_dir)
        ensure_dir(self.sqlite_path.parent)
        ensure_dir(self.csv_dir)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.sqlite_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emotion_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    location TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    raw_emotion TEXT NOT NULL,
                    hospital_emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    intensity INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    alert_sent INTEGER NOT NULL,
                    message TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def insert_event(self, event: EmotionEvent) -> None:
        data = asdict(event)
        data["alert_sent"] = int(event.alert_sent)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO emotion_events (
                    timestamp, location, person_id, raw_emotion, hospital_emotion,
                    confidence, intensity, risk_level, alert_sent, message
                ) VALUES (
                    :timestamp, :location, :person_id, :raw_emotion, :hospital_emotion,
                    :confidence, :intensity, :risk_level, :alert_sent, :message
                )
                """,
                data,
            )
            conn.commit()

    def recent_events(self, limit: int = 100) -> list[dict[str, object]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM emotion_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def export_csv(self, output_path: str | Path | None = None) -> Path:
        output = Path(output_path) if output_path else self.csv_dir / "emotion_events.csv"
        ensure_dir(output.parent)
        rows = self.recent_events(limit=100000)
        fieldnames = [
            "id",
            "timestamp",
            "location",
            "person_id",
            "raw_emotion",
            "hospital_emotion",
            "confidence",
            "intensity",
            "risk_level",
            "alert_sent",
            "message",
        ]
        with output.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return output
