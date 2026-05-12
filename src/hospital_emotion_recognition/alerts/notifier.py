from __future__ import annotations

import time
from dataclasses import dataclass, field

from hospital_emotion_recognition.storage.database import EmotionEvent, EventStore


@dataclass
class AlertDispatcher:
    store: EventStore
    cooldown_seconds: int = 10
    enable_sms: bool = False
    enable_app_push: bool = False
    _last_sent_at: dict[str, float] = field(default_factory=dict)

    def dispatch(self, event: EmotionEvent) -> bool:
        key = f"{event.location}:{event.person_id}:{event.hospital_emotion}:{event.risk_level}"
        current_time = time.time()
        last_sent_at = self._last_sent_at.get(key, 0)
        can_send = event.alert_sent and (current_time - last_sent_at >= self.cooldown_seconds)
        event.alert_sent = can_send
        self.store.insert_event(event)
        if can_send:
            self._last_sent_at[key] = current_time
            self._send(event)
        return can_send

    def _send(self, event: EmotionEvent) -> None:
        # Real hospital deployment can replace this with HIS, app push, SMS, or message queue integration.
        channels = ["console"]
        if self.enable_sms:
            channels.append("sms")
        if self.enable_app_push:
            channels.append("app_push")
        print(f"[ALERT:{'/'.join(channels)}] {event.message}")
