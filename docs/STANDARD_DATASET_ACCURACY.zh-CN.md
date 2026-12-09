# 标准数据集准确率评测报告（LFW 与 WIDER FACE）

[English](STANDARD_DATASET_ACCURACY.md) | [简体中文](STANDARD_DATASET_ACCURACY.zh-CN.md) | [日本語](STANDARD_DATASET_ACCURACY.ja.md)

**评测日期**：2026-10-28 · **平台**：Apple M4 Pro / 24 GiB（macOS ARM64，未启用 FTZ/DAZ）

## 核心结论速览

在 **LFW 全部 6,000 官方配对**、**WIDER FACE 全部 3,226 张验证图** 与 **50 身份 1,051 张留出人脸** 上，Python 与 C++ 独立完成推理并通过第三方参考复算，**双实现指标完全一致**。

| 评测任务 | 任务内容 | Python | C++ |
| --- | --- | ---: | ---: |
| **LFW（6,000 对，10 折）** | 双骨干融合特征同人/异人验证 | **99.13%** | **99.13%** |
| **WIDER FACE Easy（全验证集）** | SCRFD 人脸检测 AP（×100） | **85.49** | **85.49** |
| **WIDER FACE Medium（全验证集）** | SCRFD 人脸检测 AP（×100） | **79.48** | **79.48** |
| **WIDER FACE Hard（全验证集）** | SCRFD 人脸检测 AP（×100） | **48.84** | **48.84** |
| **声优 50 类历史留出集** | 闭集 Top-1 身份分类 | **98.48%** | **98.48%** |

- **C++ 迁移零精度损失**：全部指标与逐样本判定与 Python 一致。
- **主要短板**：当前部署参数（`640×640`、分数阈值 `0.50`）下，WIDER FACE **Hard AP（48.84）** 在极小脸/遮挡场景仍有明显漏检。
- **配套速度报告**：耗时、内存与吞吐见 [标准数据集性能基准](STANDARD_DATASET_BENCHMARK.zh-CN.md)。

![三项独立评测任务及其对应指标](figures/accuracy/benchmark_tasks.svg)

---

## 1. LFW 全部 6,000 对十折验证

- **协议**：使用官方 `pairs.txt`（`SHA-256: ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592`，10 折 × 600 对 = 6,000 对，涉及 7,701 张不同原图；[LFW 镜像](https://huggingface.co/datasets/DerrickUnleashed/LFW/tree/f7571fa9dd5a5c31ab781de5227c6f1b6171c0c5)，与 [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py) 一致）。
- **流程**：沿用 SCRFD 取最大面积人脸 → 五点对齐 → 冻结 AdaFace IR101 + R50 特征融合（无翻转/多尺度增强，不使用 50 类分类头）。每折仅用其余 5,400 对选择平方欧氏距离阈值（`0, 0.01, …, 3.99`；参考 [InsightFace 实现](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/recognition/arcface_torch/eval/verification.py)）。
- **严格漏检口径**：双方均成功检出 **7,691 / 7,701** 张；其余 10 张漏检所涉及的 **18 个配对全部计错**，不做中心裁剪回退，分母保持全部 6,000 对。

![LFW 十折验证协议](figures/accuracy/lfw_protocol.svg)

| 特征方案 | 判对数 / 6,000 | 十折平均准确率 | 折间标准差 |
| --- | ---: | ---: | ---: |
| AdaFace IR101 | 5,949 | 99.15% | 0.62 百分点 |
| InsightFace R50 | 5,948 | 99.13% | 0.60 百分点 |
| **双骨干融合（当前生产）** | **5,948** | **99.13%** | **0.60 百分点** |

- **各折判对（/600）**：`593, 597, 598, 585, 596, 595, 598, 595, 594, 597` · **细分**：`TP = 2,956`、`TN = 2,992`、`FP = 1`、`FN = 33`，漏检计错 `18` 对。
- **质量门控说明**：标准特征验证不因模糊或小脸丢弃样本（5,951 / 6,000 对两图均通过应用质量门控）。

![LFW 十折逐折准确率与均值](figures/accuracy/lfw_fold_accuracy.svg)

![LFW 6,000 对判定与漏检分解](figures/accuracy/lfw_errors.svg)

---

## 2. WIDER FACE 全量验证集检测 AP（3,226 张）

在全部 3,226 张 [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html) 验证图（**39,708** 个标注人脸；Easy `7,211`、Medium `13,319`、Hard `31,958`）上，使用**当前生产部署参数**（`det_500m.onnx`、`640×640`、长边上限 `1920`、分数 ≥ `0.50`、NMS IoU `0.40`，共保留 `16,264` 个框），按官方 MATLAB 规则（`IoU ≥ 0.5` 含 `+1` 面积口径、1,000 档 PR 积分；[官方工具](http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip)）评分。

![WIDER FACE 官方匹配与 AP 计算协议](figures/accuracy/wider_protocol.svg)

| 难度子集 | AP（×100） | 最大召回率（当前保留框） |
| --- | ---: | ---: |
| **Easy** | **85.49** | 85.95% |
| **Medium** | **79.48** | 79.80% |
| **Hard** | **48.84** | 49.08% |

Python 与 C++ 的全部检测框、分数与 1,000 档 PR 完全一致。

![WIDER FACE 三难度实测 PR 曲线与高精局部放大](figures/accuracy/wider_pr_curves.svg)

---

## 3. 声优 50 类历史留出集重新推理（1,051 裁剪）

| 指标（1,051 张对齐裁剪） | Python | C++ |
| --- | ---: | ---: |
| Top-1 / Top-5 准确率 | **98.48%**（1,035/1,051） / **99.14%** | **98.48%** / **99.14%** |
| 0.95 自动接受（其中误接受） | 1,011（4） | 1,011（4） |
| 转人工复核 | 40 | 40 |
| 最大绝对概率差 | — | `3.58e-7` |

![声优 50 类留出集 0.95 阈值判定分解](figures/accuracy/holdout_decisions.svg)

---

## 4. 一致性审计与公开证据

- **C++ 特征一致性（LFW）**：7,701 张原图检测掩码、框、五点与质量标记 100% 一致；最大特征差 `2.98e-8`，最大配对距离差 `4.77e-7`，6,000/6,000 配对判定一致。
- **独立复算**：LFW 使用 `KFold(shuffle=False)` 复算；WIDER 使用第三方 [WiderFace-Evaluation 参考实现](https://github.com/wondervictor/WiderFace-Evaluation/blob/53474e0d35ecdd019052d4fff0813ea4037bd0cd/evaluation.py) 逐档核对全部 1,000 档 PR。

![真值准确率、双实现一致性与独立参考复算流程](figures/accuracy/validation_evidence.svg)

| 关键证据 | SHA-256 |
| --- | --- |
| 官方 WIDER 评估工具包 | `1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a` |
| 完整输入清单 | `2b959830a950424206a6f439d3c3ab5e744fd1a6c2d5520bb9eaa52369396799` |
| 最终准确率结果（`accuracy.json`） | `6d83a994faece8300fdba89e4e23dcb310c50de12703ba6a6d53106f9d104ec5` |

本地忽略证据位于 `data/experiments/standard-accuracy-20261028/`。图表由 [draw_documentation_figures.py](../tools/draw_documentation_figures.py) 生成，详见 [图表说明](figures/README.zh-CN.md)。
