# 不同训练方案对比记录模板

运行命令：

```bash
python scripts/train_all.py
```

快速调试命令：

```bash
python scripts/train_all.py --models simple_cnn --epochs 1 --batch-size 8
```

正式训练建议：

```bash
python scripts/train_all.py --models resnet18 mobilenet_v3_small swin_t --epochs 20 --batch-size 16
```

单独训练 Swin Transformer Tiny：

```bash
python scripts/train_swin_t.py
```

训练完成后，将 `outputs/experiments/model_comparison.csv` 的内容填入下表。

| 模型 | 训练策略 | Accuracy | Macro Precision | Macro Recall | Macro F1 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | 迁移学习 + 微调 | 自动生成 | 自动生成 | 自动生成 | 自动生成 | 准确率优先 |
| MobileNetV3 Small | 轻量迁移学习 + 微调 | 自动生成 | 自动生成 | 自动生成 | 自动生成 | 实时部署优先 |
| Swin Transformer Tiny | Transformer 迁移学习 + 微调 | 自动生成 | 自动生成 | 自动生成 | 自动生成 | 高表达能力对比 |

应插入的图：

1. `outputs/experiments/resnet18/training_curves.png`
2. `outputs/experiments/mobilenet_v3_small/training_curves.png`
3. `outputs/experiments/swin_t/training_curves.png`
4. `outputs/experiments/<最佳模型>/confusion_matrix.png`
5. `outputs/experiments/model_comparison.png`
