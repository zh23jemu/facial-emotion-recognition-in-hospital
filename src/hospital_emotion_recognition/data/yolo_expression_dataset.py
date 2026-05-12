from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from hospital_emotion_recognition.config import DatasetConfig, resolve_path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ExpressionSample:
    image_path: Path
    label_path: Path
    class_id: int
    bbox_xywhn: tuple[float, float, float, float]


def _find_child_dir(parent: Path, candidates: list[str]) -> Path:
    for name in candidates:
        candidate = parent / name
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot find any of {candidates} under {parent}")


def _parse_yolo_label(label_path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
    objects: list[tuple[int, tuple[float, float, float, float]]] = []
    if not label_path.exists():
        return objects
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        xc, yc, width, height = map(float, parts[1:5])
        objects.append((class_id, (xc, yc, width, height)))
    return objects


def yolo_to_pixel_bbox(
    bbox_xywhn: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding: float = 0.0,
) -> tuple[int, int, int, int]:
    xc, yc, width, height = bbox_xywhn
    box_width = width * image_width
    box_height = height * image_height
    x1 = (xc * image_width) - box_width / 2
    y1 = (yc * image_height) - box_height / 2
    x2 = x1 + box_width
    y2 = y1 + box_height

    pad_x = box_width * padding
    pad_y = box_height * padding
    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))
    x2 = min(image_width, int(round(x2 + pad_x)))
    y2 = min(image_height, int(round(y2 + pad_y)))
    return x1, y1, x2, y2


def discover_samples(config: DatasetConfig, split: str, base_dir: Path | None = None) -> list[ExpressionSample]:
    dataset_root = resolve_path(config.root, base_dir=base_dir)
    if not dataset_root.exists():
        candidates = sorted(Path.cwd().glob("*/expression"))
        if candidates:
            dataset_root = candidates[0]
    split_dir = dataset_root / split
    image_dir = _find_child_dir(split_dir, config.image_dir_candidates)
    label_dir = _find_child_dir(split_dir, config.label_dir_candidates)

    samples: list[ExpressionSample] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        for class_id, bbox in _parse_yolo_label(label_path):
            if not 0 <= class_id < len(config.class_names):
                continue
            samples.append(ExpressionSample(image_path=image_path, label_path=label_path, class_id=class_id, bbox_xywhn=bbox))
    if not samples:
        raise RuntimeError(f"No valid samples found in {split_dir}")
    return samples


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15)], p=0.6),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class YoloExpressionDataset(Dataset):
    def __init__(
        self,
        config: DatasetConfig,
        split: str,
        train: bool = False,
        base_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.samples = discover_samples(config, split=split, base_dir=base_dir)
        self.transform = build_transforms(config.image_size, train=train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            x1, y1, x2, y2 = yolo_to_pixel_bbox(
                sample.bbox_xywhn,
                image_width=width,
                image_height=height,
                padding=self.config.crop_padding,
            )
            if (x2 - x1) >= self.config.min_box_size and (y2 - y1) >= self.config.min_box_size:
                image = image.crop((x1, y1, x2, y2))
            tensor = self.transform(image)
        return tensor, sample.class_id


def class_counts(samples: list[ExpressionSample], class_names: list[str]) -> dict[str, int]:
    counts = {name: 0 for name in class_names}
    for sample in samples:
        counts[class_names[sample.class_id]] += 1
    return counts
