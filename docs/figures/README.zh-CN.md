# 文档图表来源与复现说明

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

全部 22 张文档图表均仅从**公开汇总 JSON** 以代码自动绘制（不运行模型推理、不读取原始照片），同时提供 **SVG**、**300–400 dpi PNG** 与 **可编辑 PDF（`pdf.fonttype = 42`）**，统一采用现代无衬线字体（**Comic Sans MS** + **Resource Han Rounded CN**）。

## 复现命令

在仓库根目录执行：

```bash
# 1. 架构与标准数据集准确率图表（19 张）
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_documentation_figures.py

# 仅重绘指定图表：
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_documentation_figures.py --only wider_pr_curves lfw_fold_accuracy

# 2. 606 身份模型评测报告图表（3 张）
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_model_accuracy_report.py
```

## 架构与标准数据集图表目录（`draw_documentation_figures.py`）

汇总数据：[accuracy/aggregate_metrics.json](accuracy/aggregate_metrics.json) · 构建清单：[manifest.json](manifest.json)。

| 所属文档 | 图表内容 | SVG | PNG | PDF |
| --- | --- | --- | --- | --- |
| 技术架构 | 识别与复核主流程 | [SVG](architecture/recognition_pipeline.svg) | [PNG](architecture/recognition_pipeline.png) | [PDF](architecture/recognition_pipeline.pdf) |
| 技术架构 | SCRFD 多尺度输出与 NMS | [SVG](architecture/scrfd_detector.svg) | [PNG](architecture/scrfd_detector.png) | [PDF](architecture/scrfd_detector.pdf) |
| 技术架构 | 五点对齐几何与模板 | [SVG](architecture/five_point_alignment.svg) | [PNG](architecture/five_point_alignment.png) | [PDF](architecture/five_point_alignment.pdf) |
| 技术架构 | 色彩通道、特征融合与分类头 | [SVG](architecture/feature_fusion.svg) | [PNG](architecture/feature_fusion.png) | [PDF](architecture/feature_fusion.pdf) |
| 技术架构 | 离线训练与原生参数导出 | [SVG](architecture/training_pipeline.svg) | [PNG](architecture/training_pipeline.png) | [PDF](architecture/training_pipeline.pdf) |
| 技术架构 | 拟合集与历史留出划分 | [SVG](architecture/data_split.svg) | [PNG](architecture/data_split.png) | [PDF](architecture/data_split.pdf) |
| 技术架构 | FTZ/DAZ 浮点状态守卫作用域 | [SVG](architecture/denormal_scope.svg) | [PNG](architecture/denormal_scope.png) | [PDF](architecture/denormal_scope.pdf) |
| 技术架构 | Go HTTP、C ABI 与 C++ 分层 | [SVG](architecture/native_runtime.svg) | [PNG](architecture/native_runtime.png) | [PDF](architecture/native_runtime.pdf) |
| 技术架构 | 双骨干并行与汇合 | [SVG](architecture/inference_parallel.svg) | [PNG](architecture/inference_parallel.png) | [PDF](architecture/inference_parallel.pdf) |
| 技术架构 | 在途槽位、单推理门与取消 | [SVG](architecture/request_lifecycle.svg) | [PNG](architecture/request_lifecycle.png) | [PDF](architecture/request_lifecycle.pdf) |
| 技术架构 | 资产校验与模型启动 | [SVG](architecture/model_startup.svg) | [PNG](architecture/model_startup.png) | [PDF](architecture/model_startup.pdf) |
| 准确率报告 | 三项独立评测任务 | [SVG](accuracy/benchmark_tasks.svg) | [PNG](accuracy/benchmark_tasks.png) | [PDF](accuracy/benchmark_tasks.pdf) |
| 准确率报告 | LFW 十折评估协议 | [SVG](accuracy/lfw_protocol.svg) | [PNG](accuracy/lfw_protocol.png) | [PDF](accuracy/lfw_protocol.pdf) |
| 准确率报告 | LFW 判对、判错与漏检分解 | [SVG](accuracy/lfw_errors.svg) | [PNG](accuracy/lfw_errors.png) | [PDF](accuracy/lfw_errors.pdf) |
| 准确率报告 | LFW 逐折准确率（`97.0–100.25%`） | [SVG](accuracy/lfw_fold_accuracy.svg) | [PNG](accuracy/lfw_fold_accuracy.png) | [PDF](accuracy/lfw_fold_accuracy.pdf) |
| 准确率报告 | WIDER FACE 匹配与 AP 协议 | [SVG](accuracy/wider_protocol.svg) | [PNG](accuracy/wider_protocol.png) | [PDF](accuracy/wider_protocol.pdf) |
| 准确率报告 | WIDER 三难度 PR 曲线（含高精放大） | [SVG](accuracy/wider_pr_curves.svg) | [PNG](accuracy/wider_pr_curves.png) | [PDF](accuracy/wider_pr_curves.pdf) |
| 准确率报告 | 声优 50 类留出集 0.95 判定 | [SVG](accuracy/holdout_decisions.svg) | [PNG](accuracy/holdout_decisions.png) | [PDF](accuracy/holdout_decisions.pdf) |
| 准确率报告 | 真值、一致性与复算证据链 | [SVG](accuracy/validation_evidence.svg) | [PNG](accuracy/validation_evidence.png) | [PDF](accuracy/validation_evidence.pdf) |

## 606 身份评测报告图表目录（`draw_model_accuracy_report.py`）

用于 [606 身份模型评测报告](../MODEL_ACCURACY_20261103.zh-CN.md)。数据：[aggregate_metrics.json](model_accuracy_20261103/aggregate_metrics.json) · 清单：[figure_manifest.json](model_accuracy_20261103/figure_manifest.json) · 历史记录：[quality_review.json](model_accuracy_20261103/quality_review.json)。

| 图表内容 | PNG（400 dpi） | PDF | SVG |
| --- | --- | --- | --- |
| 两版模型各自留出集描述性指标 | [PNG](model_accuracy_20261103/model_version_metrics.png) | [PDF](model_accuracy_20261103/model_version_metrics.pdf) | [SVG](model_accuracy_20261103/model_version_metrics.svg) |
| 606 身份 0.95 处置与 54 错例拦截分解 | [PNG](model_accuracy_20261103/model606_threshold_outcomes.png) | [PDF](model_accuracy_20261103/model606_threshold_outcomes.pdf) | [SVG](model_accuracy_20261103/model606_threshold_outcomes.svg) |
| 606 身份单人拟合与留出样本分布 | [PNG](model_accuracy_20261103/model606_sample_support.png) | [PDF](model_accuracy_20261103/model606_sample_support.pdf) | [SVG](model_accuracy_20261103/model606_sample_support.svg) |

## 内置质量校验

绘图脚本自动检查文字框不越界、100% 字形覆盖、零 Matplotlib 警告、十折均值一致性、召回率单调性以及 PR 包络积分与 AP 的数值一致。
