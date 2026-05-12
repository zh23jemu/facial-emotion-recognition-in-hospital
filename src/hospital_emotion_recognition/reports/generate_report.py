from __future__ import annotations

from pathlib import Path

import pandas as pd

from hospital_emotion_recognition.config import load_config
from hospital_emotion_recognition.storage.database import EventStore
from hospital_emotion_recognition.utils import ensure_dir


def dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return ""
    columns = [str(column) for column in dataframe.columns]
    rows = dataframe.astype(str).values.tolist()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def generate_markdown_report(
    config_path: str = "configs/default.yaml",
    comparison_csv: str = "outputs/experiments/model_comparison.csv",
    output_path: str = "outputs/reports/experiment_report.md",
) -> Path:
    config = load_config(config_path)
    output = Path(output_path)
    ensure_dir(output.parent)
    comparison_path = Path(comparison_csv)

    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        comparison_table = dataframe_to_markdown(
            comparison[
            [
                "model_name",
                "best_epoch",
                "best_val_accuracy",
                "best_val_macro_precision",
                "best_val_macro_recall",
                "best_val_macro_f1",
                "elapsed",
            ]
            ]
        )
    else:
        comparison_table = "训练尚未执行。运行 `python scripts/train_all.py` 后会自动生成对比表。"

    store = EventStore(config.alerts.sqlite_path, config.alerts.csv_dir)
    recent_events = pd.DataFrame(store.recent_events(limit=20))
    event_table = dataframe_to_markdown(recent_events) if not recent_events.empty else "暂无预警/识别历史。"

    text = f"""# 面向医院场景的实时人脸情绪识别系统实验报告

## 数据集

- 数据路径：`{config.dataset.root}`
- 原始类别：{", ".join(config.dataset.class_names)}
- 医院核心情绪映射：`Happiness -> Pleasure`，`Neutral -> Calm`，`Fear/Sadness/Surprise -> Anxiety`，`Anger -> Anger`，`Disgust -> Irritability`
- 样本处理：读取 YOLO 标注框，将人脸区域按 `{config.dataset.crop_padding}` 的比例扩边裁剪，再缩放为 `{config.dataset.image_size} x {config.dataset.image_size}` 输入模型。

## 训练过程

1. 基线模型 `simple_cnn` 从零训练，用于验证数据集可学习性。
2. `resnet18` 使用 ImageNet 预训练权重迁移学习，先冻结主干 `{config.training.freeze_backbone_epochs}` 个 epoch，再全量微调。
3. `mobilenet_v3_small` 使用轻量化迁移学习，用于实时摄像头部署。
4. 损失函数采用交叉熵；类别不均衡时启用类别权重与加权采样；评价指标包含 Accuracy、Macro Precision、Macro Recall、Macro F1 和混淆矩阵。

## 不同训练方案对比

{comparison_table}

## 结果图像

- 训练曲线：`outputs/experiments/<model_name>/training_curves.png`
- 混淆矩阵：`outputs/experiments/<model_name>/confusion_matrix.png`
- 模型对比柱状图：`outputs/experiments/model_comparison.png`
- 分类报告：`outputs/experiments/<model_name>/classification_report.json`

## 预警机制

- 中风险：负向或紧张类医院情绪强度 >= `{config.alerts.medium_threshold}`
- 高风险：负向或紧张类医院情绪强度 >= `{config.alerts.high_threshold}`
- 预警情绪：{", ".join(config.alerts.warning_emotions)}
- 预警记录存储：`{config.alerts.sqlite_path}`

## 最近识别/预警记录

{event_table}
"""
    output.write_text(text, encoding="utf-8")
    return output


def main() -> None:
    output = generate_markdown_report()
    print(f"Report saved to {output.resolve()}")


if __name__ == "__main__":
    main()
