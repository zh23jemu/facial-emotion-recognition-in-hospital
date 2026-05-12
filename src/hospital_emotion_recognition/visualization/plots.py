from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hospital_emotion_recognition.utils import ensure_dir


def plot_training_curves(history_csv: str | Path, output_path: str | Path) -> None:
    history = pd.read_csv(history_csv)
    output = Path(output_path)
    ensure_dir(output.parent)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="train")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="val")
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="val macro-F1")
    axes[1].set_title("Accuracy / F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_confusion_matrix(matrix: np.ndarray, class_names: list[str], output_path: str | Path, normalize: bool = True) -> None:
    output = Path(output_path)
    ensure_dir(output.parent)
    values = matrix.astype(float)
    if normalize:
        row_sum = values.sum(axis=1, keepdims=True)
        values = np.divide(values, np.maximum(row_sum, 1), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            text = f"{values[row, col]:.2f}" if normalize else str(matrix[row, col])
            ax.text(col, row, text, ha="center", va="center", color="black", fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_model_comparison(comparison_csv: str | Path, output_path: str | Path) -> None:
    dataframe = pd.read_csv(comparison_csv)
    output = Path(output_path)
    ensure_dir(output.parent)
    metrics = ["best_val_accuracy", "best_val_macro_f1", "best_val_macro_recall"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(dataframe))
    width = 0.24
    for index, metric in enumerate(metrics):
        ax.bar(x + (index - 1) * width, dataframe[metric], width=width, label=metric.replace("best_val_", ""))
    ax.set_xticks(x, dataframe["model_name"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Different Training Strategies Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
