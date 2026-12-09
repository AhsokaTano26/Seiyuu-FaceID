# Standard-Dataset Accuracy Report (LFW & WIDER FACE)

[English](STANDARD_DATASET_ACCURACY.md) | [简体中文](STANDARD_DATASET_ACCURACY.zh-CN.md) | [日本語](STANDARD_DATASET_ACCURACY.ja.md)

**Evaluation Date**: 2026-10-28 · **Platform**: Apple M4 Pro / 24 GiB (macOS ARM64, FTZ/DAZ off)

## TL;DR

Full standard-dataset accuracy protocols were executed independently in **Python** and **C++** across all **6,000 LFW pairs**, all **3,226 WIDER FACE validation images**, and a fresh rerun of the **1,051-face 50-class holdout**. Python and C++ produced **identical metrics** on every task, verified by independent reference recalculations.

| Benchmark | Task | Python | C++ |
| --- | --- | ---: | ---: |
| **LFW (6,000 pairs, 10-fold)** | Dual-backbone same/different verification | **99.13%** | **99.13%** |
| **WIDER FACE Easy (val)** | SCRFD face detection AP (×100) | **85.49** | **85.49** |
| **WIDER FACE Medium (val)** | SCRFD face detection AP (×100) | **79.48** | **79.48** |
| **WIDER FACE Hard (val)** | SCRFD face detection AP (×100) | **48.84** | **48.84** |
| **Voice-Actor Holdout (50 classes)** | Closed-set Top-1 classification | **98.48%** | **98.48%** |

- **Zero C++ migration loss**: Every decision and metric matched between Python and C++.
- **Main weakness**: WIDER FACE **Hard AP (48.84)** reflects missed small/occluded faces under the current deployment settings (`640×640`, score threshold `0.50`).
- **Companion speed report**: Latency, RSS, and throughput are in [Standard-Dataset Runtime Benchmark](STANDARD_DATASET_BENCHMARK.md).

![Three separate evaluation tasks and their independent metrics](figures/accuracy/benchmark_tasks.svg)

---

## 1. LFW 10-Fold Verification (6,000 Pairs)

- **Protocol**: Official `pairs.txt` (`SHA-256: ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592`, 10 folds × 600 pairs = 6,000 pairs across 7,701 unique images; [LFW mirror](https://huggingface.co/datasets/DerrickUnleashed/LFW/tree/f7571fa9dd5a5c31ab781de5227c6f1b6171c0c5), matching [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py)).
- **Pipeline**: Existing SCRFD detector (largest face by area) → 5-point alignment → frozen AdaFace IR101 + R50 embeddings (no flip/multiscale TTA, no 50-class head). Each fold selects a squared-Euclidean threshold (`0, 0.01, …, 3.99`) on the other 5,400 pairs only ([InsightFace protocol](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/recognition/arcface_torch/eval/verification.py)).
- **Strict missed-detection accounting**: Both runtimes detected **7,691 / 7,701** images; all **18 pairs** touched by the 10 missed images were counted as **incorrect** (no center-crop fallback, all 6,000 pairs in denominator).

![LFW ten-fold evaluation protocol](figures/accuracy/lfw_protocol.svg)

| Embeddings | Correct / 6,000 | 10-Fold Mean Accuracy | Fold SD |
| --- | ---: | ---: | ---: |
| AdaFace IR101 | 5,949 | 99.15% | 0.62 pp |
| InsightFace R50 | 5,948 | 99.13% | 0.60 pp |
| **Dual-Backbone Fusion (Production)** | **5,948** | **99.13%** | **0.60 pp** |

- **Per-fold correct (/600)**: `593, 597, 598, 585, 596, 595, 598, 595, 594, 597` · **Breakdown**: `TP = 2,956`, `TN = 2,992`, `FP = 1`, `FN = 33`, missed-detection errors = `18`.
- **Quality gate note**: Verification did not discard blurry/small faces (5,951 / 6,000 pairs passed the app's quality gate on both images).

![LFW per-fold accuracy and 10-fold mean](figures/accuracy/lfw_fold_accuracy.svg)

![LFW 6,000-pair outcome breakdown](figures/accuracy/lfw_errors.svg)

---

## 2. WIDER FACE Full Validation Detection AP (3,226 Images)

Evaluated on all 3,226 [WIDER FACE](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html) validation images (**39,708** annotated faces; Easy `7,211`, Medium `13,319`, Hard `31,958`) using **current deployment parameters** (`det_500m.onnx`, `640×640`, `max_long_edge: 1920`, score ≥ `0.50`, NMS IoU `0.40`, retaining `16,264` boxes) and official MATLAB-equivalent rules (`IoU ≥ 0.5` with `+1` pixel convention, 1,000 PR thresholds; [official eval tools](http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip), [SCRFD export](https://github.com/deepinsight/insightface/blob/c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52/detection/scrfd/tools/test_widerface.py)).

![WIDER FACE official matching and AP protocol](figures/accuracy/wider_protocol.svg)

| Difficulty Subset | AP (×100) | Max Recall (Retained Boxes) |
| --- | ---: | ---: |
| **Easy** | **85.49** | 85.95% |
| **Medium** | **79.48** | 79.80% |
| **Hard** | **48.84** | 49.08% |

Python and C++ produced identical boxes, scores, and all 1,000 PR thresholds.

![Measured WIDER FACE precision-recall curves with high-precision inset](figures/accuracy/wider_pr_curves.svg)

---

## 3. Fresh 50-Class Holdout Rerun (1,051 Crops)

| Metric (1,051 Aligned Crops) | Python | C++ |
| --- | ---: | ---: |
| Top-1 / Top-5 Accuracy | **98.48%** (1,035/1,051) / **99.14%** | **98.48%** / **99.14%** |
| Auto-Accepted at `0.95` (false accepts) | 1,011 (4) | 1,011 (4) |
| Routed to `review` | 40 | 40 |
| Max Abs Probability Diff | — | `3.58e-7` |

![50-class holdout threshold 0.95 decisions](figures/accuracy/holdout_decisions.svg)

---

## 4. Parity Audit & Evidence

- **C++ Feature Parity (LFW)**: 100% match across all 7,701 images on detection masks, boxes, landmarks, and quality flags; max feature diff `2.98e-8`, max pair-distance diff `4.77e-7`, 6,000/6,000 identical pair decisions (via a separate evaluation-only export wrapper calling the unmodified `detect → align → embed` core).
- **Independent Recalculation**: Verified with `KFold(shuffle=False)` for LFW and an independent [WiderFace-Evaluation reference](https://github.com/wondervictor/WiderFace-Evaluation/blob/53474e0d35ecdd019052d4fff0813ea4037bd0cd/evaluation.py) across all 1,000 PR thresholds.

![Validation evidence flow: ground-truth accuracy, implementation parity, and independent audit](figures/accuracy/validation_evidence.svg)

| Evidence | SHA-256 |
| --- | --- |
| Official WIDER eval tools archive | `1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a` |
| Complete input manifest | `2b959830a950424206a6f439d3c3ab5e744fd1a6c2d5520bb9eaa52369396799` |
| Final accuracy summary (`accuracy.json`) | `6d83a994faece8300fdba89e4e23dcb310c50de12703ba6a6d53106f9d104ec5` |

Local ignored evidence: `data/experiments/standard-accuracy-20261028/`. Figures are generated by [draw_documentation_figures.py](../tools/draw_documentation_figures.py); see [Figure Sources](figures/README.md).
