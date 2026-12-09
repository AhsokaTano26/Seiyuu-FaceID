# 分类头训练与优化指南

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

当前部署的分类头基于融合后的冻结 **AdaFace IR101 + InsightFace R50** 特征，采用多项逻辑回归（`C=1`、平衡类别权重、随机种子 `20261014`）。训练阶段依赖 `scikit-learn 1.9.1`，而推理运行时仅需 NumPy + ONNX Runtime。

## 复现默认 50 身份分类头

来源分组不重叠的冻结特征存放在本地 `data/training/`（3,574 条训练 + 490 条验证 = 4,064 条拟合样本；1,051 条留出测试样本不参与拟合）。

```bash
# 1. 训练分类头（仅写入新路径，不会覆盖已部署的 models/selected/）
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# 2. 使用冻结特征评估
uv run python tools/evaluate.py

# 3. 从对齐裁剪重新提取特征，验证端到端 ONNX 一致性
uv run python tools/evaluate.py --reextract
```

> [!TIP]
> 新增照片或身份时，请先通过 Streamlit 界面完成人工审核，再准备新的数据划分并重新训练分类头。上线新的 `classifier.npz` 为独立操作步骤。

## 候选分类头搜索与骨干测速

```bash
# 在 3 折来源连通分量不重叠的交叉验证下，对比 50 组固定分类头配置
uv run --extra training python tools/optimize_classifier.py --output data/experiments/head-search

# 测试双骨干不同线程配置的速度
uv run python tools/benchmark_classifier.py --threads 1 2 4 --output data/experiments/backbone-speed.json
```

### 搜索协议与边界说明

- **选优顺序**：按 3 折 OOF 的汇总 Top-1 → 有支持度类别的 Macro-F1 → Log Loss 依次排序（单连通分量身份仅参与训练，不计入 OOF 指标）。
- **留出集零调参**：胜出配置在输出 `classifier.npz` 后，才在第二开发划分与历史测试集上一次性对照，期间不再调参。
- **历史测试集复用提醒**：50 身份历史测试集曾在早期模型选择中复用，独立泛化估计需要全新测试集。2026-10-27 实验中由于候选头在历史测试集上回退，最终保留了原分类头，并通过双骨干并行实现了运行时提速，详见 [分类头优化报告](../docs/CLASSIFIER_OPTIMIZATION.zh-CN.md)。
- **606 身份发布版**：使用独立冻结数据集与分类头，详见 [606 身份评测报告](../docs/MODEL_ACCURACY_20261103.zh-CN.md)。
