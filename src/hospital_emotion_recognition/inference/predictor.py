from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from hospital_emotion_recognition.models import create_model
from hospital_emotion_recognition.utils import get_device


class EmotionPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path,
        model_name: str | None = None,
        class_names: list[str] | None = None,
        hospital_emotion_map: dict[str, str] | None = None,
        image_size: int = 224,
    ) -> None:
        self.device = get_device()
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.class_names = class_names or checkpoint.get("class_names")
        if not self.class_names:
            raise ValueError("class_names must be provided or saved in checkpoint")
        self.hospital_emotion_map = hospital_emotion_map or checkpoint.get("hospital_emotion_map", {})
        self.image_size = int(checkpoint.get("image_size", image_size))
        self.model_name = checkpoint.get("model_name") or model_name or "mobilenet_v3_small"
        self.model = create_model(self.model_name, num_classes=len(self.class_names), pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def predict_pil(self, image: Image.Image) -> dict[str, object]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
        confidence, class_id = torch.max(probabilities, dim=0)
        raw_emotion = self.class_names[int(class_id)]
        hospital_emotion = self.hospital_emotion_map.get(raw_emotion, raw_emotion)
        return {
            "class_id": int(class_id),
            "raw_emotion": raw_emotion,
            "hospital_emotion": hospital_emotion,
            "confidence": float(confidence),
            "probabilities": {name: float(probabilities[index]) for index, name in enumerate(self.class_names)},
        }
