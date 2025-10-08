# MambaVision 花朵图像分类工具

基于 MambaVision 的花朵图像分类工具，支持 14 种常见花朵的识别。

## 功能特性

- 🌸 支持 14 种花朵分类：康乃馨、鸢尾花、风铃草、金英花、玫瑰、落新妇、郁金香、金盏花、蒲公英、金鸡菊、黑眼菊、睡莲、向日葵、雏菊
- 🚀 基于 MambaVision 模型，高效准确
- 📊 完整的训练、评估和推理流程
- 🎨 Gradio 网页演示界面
- 📈 TensorBoard 训练日志支持
- 💾 检查点管理和恢复训练
- 🔧 灵活的配置系统

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 训练模型

```bash
# 使用默认配置训练
python train.sh

# 指定模型和参数
python train.py --model mamba_vision_T --batch-size 32 --epochs 100 --lr 1e-4

# 从检查点恢复训练
python train.py --resume checkpoints/checkpoint_latest.pth
```

### 2. 评估模型

```bash
# 在验证集上评估
python evaluate.py checkpoints/model_best.pth

# 在训练集上评估
python evaluate.py checkpoints/model_best.pth --split train

# 指定输出目录
python evaluate.py checkpoints/model_best.pth --output-dir eval_results
```

评估脚本会生成：

- 分类报告（classification_report.json）
- 混淆矩阵（confusion_matrix.png）
- 预测结果（predictions.json）

### 3. Gradio 演示

```bash
python gradio_demo.py checkpoints/model_best.pth
```
