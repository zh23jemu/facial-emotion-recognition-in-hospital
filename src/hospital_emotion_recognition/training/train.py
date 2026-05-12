from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.data.yolo_expression_dataset import YoloExpressionDataset
from hospital_emotion_recognition.models import create_model, unfreeze_model
from hospital_emotion_recognition.training.metrics import EvaluationResult, compute_metrics
from hospital_emotion_recognition.utils import ensure_dir, format_seconds, get_device, save_json, set_seed
from hospital_emotion_recognition.visualization.plots import plot_confusion_matrix, plot_model_comparison, plot_training_curves


def _build_loaders(config, batch_size: int | None = None) -> tuple[DataLoader, DataLoader]:
    train_dataset = YoloExpressionDataset(config.dataset, split=config.dataset.train_split, train=True)
    val_dataset = YoloExpressionDataset(config.dataset, split=config.dataset.val_split, train=False)
    effective_batch_size = batch_size or config.training.batch_size

    sampler = None
    shuffle = True
    if config.training.weighted_sampler:
        labels = [sample.class_id for sample in train_dataset.samples]
        counts = np.bincount(labels, minlength=len(config.dataset.class_names))
        weights = 1.0 / np.maximum(counts, 1)
        sample_weights = [weights[label] for label in labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def _label_distribution(labels: list[int], class_names: list[str]) -> str:
    counts = np.bincount(labels, minlength=len(class_names))
    total = max(int(counts.sum()), 1)
    parts = []
    for index, name in enumerate(class_names):
        ratio = counts[index] / total
        parts.append(f"{name}:{counts[index]}({ratio:.1%})")
    return " ".join(parts)


def _class_weights(loader: DataLoader, num_classes: int) -> torch.Tensor | None:
    dataset = loader.dataset
    if not hasattr(dataset, "samples"):
        return None
    labels = [sample.class_id for sample in dataset.samples]
    counts = np.bincount(labels, minlength=num_classes)
    total = counts.sum()
    weights = total / np.maximum(counts, 1)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0
    all_true: list[int] = []
    all_pred: list[int] = []

    progress = tqdm(loader, leave=False, desc="train" if is_train else "val", disable=not sys.stderr.isatty())
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        running_loss += float(loss.item()) * images.size(0)
        predictions = logits.argmax(dim=1)
        all_true.extend(labels.detach().cpu().tolist())
        all_pred.extend(predictions.detach().cpu().tolist())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = running_loss / max(len(loader.dataset), 1)
    return average_loss, all_true, all_pred


def train_one_model(config_path: str, model_name: str, epochs: int | None = None, batch_size: int | None = None) -> dict[str, object]:
    config = load_config(config_path)
    set_seed(config.seed)
    device = get_device()
    num_classes = len(config.dataset.class_names)
    total_epochs = epochs or config.training.epochs

    output_dir = ensure_dir(Path(config.training.output_dir) / model_name)
    train_loader, val_loader = _build_loaders(config, batch_size=batch_size)

    freeze_backbone = config.training.use_pretrained and config.training.freeze_backbone_epochs > 0 and model_name != "simple_cnn"
    model = create_model(
        model_name,
        num_classes=num_classes,
        pretrained=config.training.use_pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    weight_tensor = _class_weights(train_loader, num_classes) if config.training.class_weighting else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor.to(device) if weight_tensor is not None else None)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1))

    best_macro_f1 = -1.0
    best_result: EvaluationResult | None = None
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    started_at = time.time()

    for epoch in range(1, total_epochs + 1):
        if freeze_backbone and epoch == config.training.freeze_backbone_epochs + 1:
            unfreeze_model(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate * 0.4, weight_decay=config.training.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_epochs - epoch + 1, 1))

        train_loss, train_true, train_pred = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_true, val_pred = _run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        train_metrics = compute_metrics(train_true, train_pred, config.dataset.class_names)
        val_metrics = compute_metrics(val_true, val_pred, config.dataset.class_names)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_metrics.accuracy,
            "train_macro_f1": train_metrics.macro_f1,
            "val_accuracy": val_metrics.accuracy,
            "val_macro_precision": val_metrics.macro_precision,
            "val_macro_recall": val_metrics.macro_recall,
            "val_macro_f1": val_metrics.macro_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"[{model_name}] epoch {epoch}/{total_epochs} "
            f"loss={train_loss:.4f}/{val_loss:.4f} "
            f"acc={train_metrics.accuracy:.4f}/{val_metrics.accuracy:.4f} "
            f"val_f1={val_metrics.macro_f1:.4f}"
        )
        print(f"[{model_name}] val_pred_dist {_label_distribution(val_pred, config.dataset.class_names)}")

        if val_metrics.macro_f1 > best_macro_f1:
            best_macro_f1 = val_metrics.macro_f1
            best_result = val_metrics
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": config.dataset.class_names,
                    "hospital_emotion_map": config.dataset.hospital_emotion_map,
                    "image_size": config.dataset.image_size,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_macro_f1,
                },
                output_dir / "best_model.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.training.patience:
                print(f"[{model_name}] early stopping at epoch {epoch}")
                break

    if best_result is None:
        raise RuntimeError(f"Training failed for {model_name}")

    elapsed = time.time() - started_at
    history_csv = output_dir / "history.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)
    plot_training_curves(history_csv, output_dir / "training_curves.png")
    plot_confusion_matrix(best_result.confusion_matrix, config.dataset.class_names, output_dir / "confusion_matrix.png")
    save_json(best_result.report, output_dir / "classification_report.json")

    summary = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_result.accuracy,
        "best_val_macro_precision": best_result.macro_precision,
        "best_val_macro_recall": best_result.macro_recall,
        "best_val_macro_f1": best_result.macro_f1,
        "elapsed_seconds": round(elapsed, 2),
        "elapsed": format_seconds(elapsed),
        "checkpoint": str((output_dir / "best_model.pt").resolve()),
    }
    save_json(summary, output_dir / "summary.json")
    return summary


def train_experiments(config_path: str, models: list[str] | None = None, epochs: int | None = None, batch_size: int | None = None) -> pd.DataFrame:
    config = load_config(config_path)
    selected_models = models or config.training.models
    summaries = [train_one_model(config_path, model_name, epochs=epochs, batch_size=batch_size) for model_name in selected_models]
    output_dir = ensure_dir(config.training.output_dir)
    comparison = pd.DataFrame(summaries).sort_values("best_val_macro_f1", ascending=False)
    comparison_csv = output_dir / "model_comparison.csv"
    comparison.to_csv(comparison_csv, index=False, encoding="utf-8-sig")
    plot_model_comparison(comparison_csv, output_dir / "model_comparison.png")

    best_checkpoint = Path(comparison.iloc[0]["checkpoint"])
    target = output_dir / "best_model.pt"
    target.write_bytes(best_checkpoint.read_bytes())
    print(f"Best checkpoint copied to {target.resolve()}")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train facial emotion recognition models.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", nargs="*", default=None, help="Model names: resnet18 mobilenet_v3_small efficientnet_b0 swin_t")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = train_experiments(args.config, models=args.models, epochs=args.epochs, batch_size=args.batch_size)
    print("\nModel comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
