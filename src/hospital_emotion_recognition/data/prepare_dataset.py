from __future__ import annotations

from pathlib import Path

import pandas as pd

from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.data.yolo_expression_dataset import class_counts, discover_samples
from hospital_emotion_recognition.utils import ensure_dir


def summarize_dataset(config_path: str = "configs/default.yaml", output_dir: str = "outputs/dataset") -> pd.DataFrame:
    config = load_config(config_path)
    output = ensure_dir(output_dir)
    rows: list[dict[str, object]] = []

    for split_name in [config.dataset.train_split, config.dataset.val_split]:
        samples = discover_samples(config.dataset, split=split_name)
        counts = class_counts(samples, config.dataset.class_names)
        for class_name, count in counts.items():
            rows.append({"split": split_name, "class_name": class_name, "count": count})

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output / "dataset_summary.csv", index=False, encoding="utf-8-sig")
    return dataframe


def main() -> None:
    dataframe = summarize_dataset()
    print(dataframe.to_string(index=False))
    print(f"\nSaved summary to {Path('outputs/dataset/dataset_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
