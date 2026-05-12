# 面向医院场景的实时人脸情绪识别系统实验报告

## 数据集

- 数据路径：`人脸表情[七种表情]数据集/expression`
- 原始类别：Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral
- 医院核心情绪映射：`Happiness -> Pleasure`，`Neutral -> Calm`，`Fear/Sadness/Surprise -> Anxiety`，`Anger -> Anger`，`Disgust -> Irritability`
- 样本处理：读取 YOLO 标注框，将人脸区域按 `0.18` 的比例扩边裁剪，再缩放为 `224 x 224` 输入模型。

## 训练过程

1. 基线模型 `simple_cnn` 从零训练，用于验证数据集可学习性。
2. `resnet18` 使用 ImageNet 预训练权重迁移学习，先冻结主干 `1` 个 epoch，再全量微调。
3. `mobilenet_v3_small` 使用轻量化迁移学习，用于实时摄像头部署。
4. 损失函数采用交叉熵；类别不均衡时启用类别权重与加权采样；评价指标包含 Accuracy、Macro Precision、Macro Recall、Macro F1 和混淆矩阵。

## 不同训练方案对比

| model_name | best_epoch | best_val_accuracy | best_val_macro_precision | best_val_macro_recall | best_val_macro_f1 | elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| resnet18 | 16 | 0.8288787483702738 | 0.7970245500089524 | 0.747378847405917 | 0.767230066170513 | 38m 20s |
| mobilenet_v3_small | 12 | 0.6926336375488917 | 0.6162101898640948 | 0.6497519252380785 | 0.6257778766351257 | 30m 33s |
| simple_cnn | 16 | 0.0710560625814863 | 0.0747220899751795 | 0.2324453153037246 | 0.0748104389323777 | 38m 35s |

## 结果图像

- 训练曲线：`outputs/experiments/<model_name>/training_curves.png`
- 混淆矩阵：`outputs/experiments/<model_name>/confusion_matrix.png`
- 模型对比柱状图：`outputs/experiments/model_comparison.png`
- 分类报告：`outputs/experiments/<model_name>/classification_report.json`

## 预警机制

- 中风险：负向或紧张类医院情绪强度 >= `60`
- 高风险：负向或紧张类医院情绪强度 >= `80`
- 预警情绪：Anger, Irritability, Anxiety
- 预警记录存储：`outputs/hospital_emotion.db`

## 最近识别/预警记录

暂无预警/识别历史。
