# 面向医院场景的实时人脸情绪识别系统

本项目基于 YOLO 标注格式的人脸表情数据集，构建面向医院候诊区、诊疗室、病房等场景的实时人脸情绪识别、分级预警和历史数据管理系统。

## 功能

- YOLO 标注数据读取：自动裁剪人脸区域进行表情分类训练。
- 多模型训练对比：`resnet18`、`mobilenet_v3_small`、`swin_t`。
- 训练结果可视化：训练曲线、混淆矩阵、模型指标对比图、分类报告 JSON。
- 实时识别：摄像头人脸检测、表情预测、医院核心情绪映射和风险等级显示。
- 分级预警：低风险、中风险、高风险，记录患者位置、情绪类型、强度和提示信息。
- 数据管理：SQLite 存储、CSV 导出、FastAPI 查询接口。

## 环境安装

```bash
pip install -r requirements.txt
pip install -e .
```

如果没有 GPU，可以先用较小 epoch 做功能验证。

## 数据集结构

默认配置已指向当前目录下的数据集：

```text
人脸表情[七种表情]数据集/expression
├── train
│   ├── image
│   └── labels
├── test
│   ├── image
│   └── labels
└── loopy.yaml
```

类别顺序：

```text
Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral
```

医院场景 5 类核心情绪映射：

```text
Happiness -> Pleasure
Neutral -> Calm
Fear/Sadness/Surprise -> Anxiety
Anger -> Anger
Disgust -> Irritability
```

## 常用命令

统计数据集：

```bash
python scripts/summarize_dataset.py
```

训练全部对比模型：

```bash
python scripts/train_all.py
```

单独训练新增的 Swin Transformer Tiny：

```bash
python scripts/train_swin_t.py
```

或手动指定：

```bash
python scripts/train_all.py --models swin_t --epochs 20 --batch-size 16
```

默认训练只使用 `CrossEntropyLoss` 类别权重处理类别不均衡；如需额外启用加权采样，可在 `configs/default.yaml` 中将 `weighted_sampler` 改为 `true`。

快速测试单个模型：

```bash
python scripts/train_all.py --models simple_cnn --epochs 1 --batch-size 8
```

启动实时摄像头识别：

```bash
python scripts/run_realtime.py --location outpatient_waiting_area
```

启动医护端接口：

```bash
python scripts/start_api.py
```

生成实验报告：

```bash
python scripts/generate_report.py
```

## 输出文件

```text
outputs/experiments/<model_name>/best_model.pt
outputs/experiments/<model_name>/history.csv
outputs/experiments/<model_name>/training_curves.png
outputs/experiments/<model_name>/confusion_matrix.png
outputs/experiments/<model_name>/classification_report.json
outputs/experiments/model_comparison.csv
outputs/experiments/model_comparison.png
outputs/hospital_emotion.db
outputs/alerts/emotion_events.csv
outputs/reports/experiment_report.md
```

## API

启动后访问：

- `GET /health`
- `POST /predict`
- `GET /events`
- `GET /events/export`

默认地址：

```text
http://127.0.0.1:8000
```

## GUI

启动桌面端：

```bash
python scripts/start_gui.py
```

GUI 支持：

- 选择并加载 `outputs/experiments/best_model.pt` 或各模型目录下的 `best_model.pt`
- 摄像头实时识别与风险等级显示
- 单张图片识别
- 最近识别/预警历史查看
- 历史记录导出 CSV
