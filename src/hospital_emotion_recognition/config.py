from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    root: str
    train_split: str = "train"
    val_split: str = "test"
    image_dir_candidates: list[str] = field(default_factory=lambda: ["image", "images"])
    label_dir_candidates: list[str] = field(default_factory=lambda: ["labels", "label"])
    image_size: int = 224
    crop_padding: float = 0.18
    min_box_size: int = 12
    class_names: list[str] = field(default_factory=list)
    hospital_emotion_map: dict[str, str] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/experiments"
    models: list[str] = field(default_factory=lambda: ["simple_cnn"])
    epochs: int = 10
    batch_size: int = 32
    num_workers: int = 0
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 5
    use_pretrained: bool = True
    freeze_backbone_epochs: int = 1
    class_weighting: bool = True
    weighted_sampler: bool = False


@dataclass
class InferenceConfig:
    checkpoint: str = "outputs/experiments/best_model.pt"
    model_name: str = "mobilenet_v3_small"
    camera_index: int = 0
    update_interval_seconds: float = 1.0
    face_detector: str = "haar"
    confidence_threshold: float = 0.45


@dataclass
class AlertConfig:
    low_threshold: int = 40
    medium_threshold: int = 60
    high_threshold: int = 80
    warning_emotions: list[str] = field(default_factory=lambda: ["Anger", "Irritability", "Anxiety"])
    cooldown_seconds: int = 10
    sqlite_path: str = "outputs/hospital_emotion.db"
    csv_dir: str = "outputs/alerts"
    enable_sms: bool = False
    enable_app_push: bool = False


@dataclass
class AppConfig:
    project_name: str
    seed: int
    dataset: DatasetConfig
    training: TrainingConfig
    inference: InferenceConfig
    alerts: AlertConfig


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_project_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (base_dir or Path.cwd()) / path


def load_config(config_path: str | Path = "configs/default.yaml", overrides: dict[str, Any] | None = None) -> AppConfig:
    config_file = Path(config_path)
    with config_file.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if overrides:
        raw = _merge_dict(raw, overrides)

    dataset = DatasetConfig(**raw["dataset"])
    training = TrainingConfig(**raw["training"])
    inference = InferenceConfig(**raw["inference"])
    alerts = AlertConfig(**raw["alerts"])
    return AppConfig(
        project_name=raw.get("project_name", "hospital_emotion_recognition"),
        seed=int(raw.get("seed", 42)),
        dataset=dataset,
        training=training,
        inference=inference,
        alerts=alerts,
    )


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    return _resolve_project_path(path_value, base_dir=base_dir)
