# 面向医院场景的实时人脸情绪识别系统设计文档

## 1. 系统目标

系统面向医院门诊候诊区、诊疗室、住院病房等场景，完成患者及候诊者表情采集、情绪识别、情绪强度估计、风险分级预警和历史数据管理。系统不替代医学诊断，仅为医护人员提供服务风险提示和干预参考。

## 2. 数据集与标签设计

本系统使用七类人脸表情数据集，原始数据采用 YOLO 标注格式，每张图片对应一个或多个人脸框及表情类别。

原始类别：

| 类别编号 | 英文类别 | 中文含义 |
| --- | --- | --- |
| 0 | Surprise | 惊讶 |
| 1 | Fear | 恐惧 |
| 2 | Disgust | 厌恶 |
| 3 | Happiness | 高兴 |
| 4 | Sadness | 悲伤 |
| 5 | Anger | 愤怒 |
| 6 | Neutral | 中性 |

医院核心情绪映射：

| 原始表情 | 医院核心情绪 | 说明 |
| --- | --- | --- |
| Happiness | Pleasure 愉悦 | 就诊体验较积极 |
| Neutral | Calm 平静 | 情绪平稳 |
| Fear, Sadness, Surprise | Anxiety 焦虑 | 紧张、担忧或突发惊讶倾向 |
| Anger | Anger 愤怒 | 医患冲突风险较高 |
| Disgust | Irritability 烦躁 | 不满、排斥、烦躁倾向 |

## 3. 训练过程

1. 读取 `train/image` 与 `train/labels`，解析 YOLO 标签。
2. 按人脸框裁剪表情区域，并按 `crop_padding=0.18` 扩边，减少框过紧导致的五官缺失。
3. 将图片缩放至 `224 x 224`，执行随机翻转、亮度/对比度扰动、轻微旋转等增强。
4. 使用交叉熵损失训练分类模型。
5. 对类别不均衡问题启用类别权重和加权采样。
6. 每个 epoch 在测试集上计算 Accuracy、Macro Precision、Macro Recall、Macro F1。
7. 以 Macro F1 作为最佳模型保存标准，输出曲线图、混淆矩阵和分类报告。

不同训练方案：

| 方案 | 模型 | 特点 | 用途 |
| --- | --- | --- | --- |
| 方案一 | ResNet18 | ImageNet 迁移学习，收敛稳定 | 准确率对照 |
| 方案二 | MobileNetV3 Small | 轻量迁移学习，模型较小 | 实时部署对照 |
| 方案三 | Swin Transformer Tiny | 基于窗口自注意力的 Transformer 迁移学习 | 高表达能力对照 |

## 4. 训练结果呈现形式

训练完成后自动生成：

- `history.csv`：每轮 loss、accuracy、macro-F1。
- `training_curves.png`：训练/验证损失曲线和准确率曲线。
- `confusion_matrix.png`：七类表情混淆矩阵。
- `classification_report.json`：每类 precision、recall、F1。
- `model_comparison.csv`：不同训练方案对比表。
- `model_comparison.png`：不同模型指标柱状图。

建议在论文或设计报告中放置：

| 模型 | 最佳 Epoch | Accuracy | Macro Precision | Macro Recall | Macro F1 | 训练耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet18 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 |
| MobileNetV3 Small | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 |
| Swin Transformer Tiny | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 | 训练后自动生成 |

## 5. 分级预警规则

系统将模型 softmax 置信度映射为 0-100 的情绪强度分数，并结合上一帧置信度变化进行动态修正。

| 风险等级 | 判定规则 | 处理方式 |
| --- | --- | --- |
| 低风险 | 非预警情绪，或强度 < 60 | 仅记录 |
| 中风险 | Anger/Irritability/Anxiety 强度 >= 60 | 控制台/API 预警记录 |
| 高风险 | Anger/Irritability/Anxiety 强度 >= 80 | 高优先级预警记录 |

预警信息包含：

- 时间
- 场景位置
- 人员编号
- 原始表情类别
- 医院核心情绪
- 情绪强度
- 风险等级
- 预警消息

## 6. 系统架构图

```mermaid
flowchart LR
    Camera[摄像头/图片输入] --> FaceDetect[人脸检测与跟踪]
    FaceDetect --> Crop[人脸区域裁剪]
    Crop --> Preprocess[归一化与增强]
    Preprocess --> Model[情绪识别模型]
    Model --> Mapping[医院核心情绪映射]
    Mapping --> Intensity[情绪强度量化]
    Intensity --> Risk[风险等级判定]
    Risk --> Alert[APP/短信/控制台预警]
    Risk --> Store[(SQLite 历史数据)]
    Store --> API[医护端 API]
    API --> Dashboard[预警查看/追溯/报表导出]
```

## 7. UML 类图

```mermaid
classDiagram
    class YoloExpressionDataset {
        +DatasetConfig config
        +list samples
        +__len__() int
        +__getitem__(index) Tensor, int
    }

    class ExpressionSample {
        +Path image_path
        +Path label_path
        +int class_id
        +tuple bbox_xywhn
    }

    class SimpleEmotionCNN {
        +Sequential features
        +Sequential classifier
        +forward(images) Tensor
    }

    class EmotionPredictor {
        +model
        +class_names
        +hospital_emotion_map
        +predict_pil(image) dict
    }

    class EmotionRisk {
        +str risk_level
        +int intensity
        +bool should_alert
        +str reason
    }

    class EmotionEvent {
        +str timestamp
        +str location
        +str person_id
        +str raw_emotion
        +str hospital_emotion
        +float confidence
        +int intensity
        +str risk_level
        +bool alert_sent
        +str message
    }

    class EventStore {
        +insert_event(event)
        +recent_events(limit) list
        +export_csv(output_path) Path
    }

    class AlertDispatcher {
        +EventStore store
        +dispatch(event) bool
    }

    YoloExpressionDataset --> ExpressionSample
    EmotionPredictor --> SimpleEmotionCNN
    EmotionPredictor --> EmotionRisk
    AlertDispatcher --> EmotionEvent
    AlertDispatcher --> EventStore
    EventStore --> EmotionEvent
```

## 8. 实时识别流程图

```mermaid
flowchart TD
    Start([开始]) --> OpenCamera[打开摄像头]
    OpenCamera --> ReadFrame[读取视频帧]
    ReadFrame --> DetectFace{是否检测到人脸}
    DetectFace -- 否 --> ShowFrame[显示画面]
    DetectFace -- 是 --> CropFace[裁剪人脸区域]
    CropFace --> Predict[模型预测七类表情]
    Predict --> MapEmotion[映射为医院五类核心情绪]
    MapEmotion --> CalcIntensity[计算情绪强度]
    CalcIntensity --> JudgeRisk{是否中高风险}
    JudgeRisk -- 否 --> SaveLow[保存低风险记录]
    JudgeRisk -- 是 --> SendAlert[生成预警并保存记录]
    SaveLow --> ShowFrame
    SendAlert --> ShowFrame
    ShowFrame --> Exit{按 q 退出}
    Exit -- 否 --> ReadFrame
    Exit -- 是 --> End([结束])
```

## 9. 系统接口

| 接口 | 方法 | 功能 |
| --- | --- | --- |
| `/health` | GET | 查看服务与模型加载状态 |
| `/predict` | POST | 上传单张人脸或表情图像进行识别 |
| `/events` | GET | 查看历史识别与预警记录 |
| `/events/export` | GET | 导出 CSV 报表 |

## 10. 隐私与安全说明

系统默认仅保存情绪识别结果和风险等级，不保存患者原始图像。真实医院部署时应接入院内权限认证、日志审计、脱敏策略和加密传输，并严格遵循医疗数据安全规范。
