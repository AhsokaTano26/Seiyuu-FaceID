# Figure Sources & Reproduction

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

All 22 documentation figures are generated programmatically from **public aggregate JSON only** (never running inference or reading source photos) in **SVG**, **300–400 dpi PNG**, and **editable PDF (`pdf.fonttype = 42`)** using modern sans-serif typography (**Comic Sans MS** + **Resource Han Rounded CN**).

## Reproduce All Figures

Run from the repository root:

```bash
# 1. Architecture & standard-dataset accuracy figures (19 figures)
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_documentation_figures.py

# Redraw specific figures only:
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_documentation_figures.py --only wider_pr_curves lfw_fold_accuracy

# 2. 606-identity model accuracy report figures (3 figures)
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_model_accuracy_report.py
```

## Architecture & Standard-Dataset Catalog (`draw_documentation_figures.py`)

Source data: [accuracy/aggregate_metrics.json](accuracy/aggregate_metrics.json) · Build manifest: [manifest.json](manifest.json).

| Document | Description | SVG | PNG | PDF |
| --- | --- | --- | --- | --- |
| Architecture | Recognition & review branches | [SVG](architecture/recognition_pipeline.svg) | [PNG](architecture/recognition_pipeline.png) | [PDF](architecture/recognition_pipeline.pdf) |
| Architecture | SCRFD multiscale outputs & NMS | [SVG](architecture/scrfd_detector.svg) | [PNG](architecture/scrfd_detector.png) | [PDF](architecture/scrfd_detector.pdf) |
| Architecture | Five-point alignment geometry | [SVG](architecture/five_point_alignment.svg) | [PNG](architecture/five_point_alignment.png) | [PDF](architecture/five_point_alignment.pdf) |
| Architecture | Color order, feature fusion & head | [SVG](architecture/feature_fusion.svg) | [PNG](architecture/feature_fusion.png) | [PDF](architecture/feature_fusion.pdf) |
| Architecture | Offline training & native export | [SVG](architecture/training_pipeline.svg) | [PNG](architecture/training_pipeline.png) | [PDF](architecture/training_pipeline.pdf) |
| Architecture | Fit vs. historical holdout split | [SVG](architecture/data_split.svg) | [PNG](architecture/data_split.png) | [PDF](architecture/data_split.pdf) |
| Architecture | FTZ/DAZ MXCSR guard scope | [SVG](architecture/denormal_scope.svg) | [PNG](architecture/denormal_scope.png) | [PDF](architecture/denormal_scope.pdf) |
| Architecture | Go HTTP, C ABI & C++ core layers | [SVG](architecture/native_runtime.svg) | [PNG](architecture/native_runtime.png) | [PDF](architecture/native_runtime.pdf) |
| Architecture | Parallel AdaFace & R50 join | [SVG](architecture/inference_parallel.svg) | [PNG](architecture/inference_parallel.png) | [PDF](architecture/inference_parallel.pdf) |
| Architecture | In-flight slots, gate & cancellation | [SVG](architecture/request_lifecycle.svg) | [PNG](architecture/request_lifecycle.png) | [PDF](architecture/request_lifecycle.pdf) |
| Architecture | Asset SHA-256 verification & startup | [SVG](architecture/model_startup.svg) | [PNG](architecture/model_startup.png) | [PDF](architecture/model_startup.pdf) |
| Accuracy | Three independent evaluation tasks | [SVG](accuracy/benchmark_tasks.svg) | [PNG](accuracy/benchmark_tasks.png) | [PDF](accuracy/benchmark_tasks.pdf) |
| Accuracy | LFW 10-fold protocol | [SVG](accuracy/lfw_protocol.svg) | [PNG](accuracy/lfw_protocol.png) | [PDF](accuracy/lfw_protocol.pdf) |
| Accuracy | LFW correct, error & missed-detection counts | [SVG](accuracy/lfw_errors.svg) | [PNG](accuracy/lfw_errors.png) | [PDF](accuracy/lfw_errors.pdf) |
| Accuracy | LFW per-fold accuracy (`97.0–100.25%`) | [SVG](accuracy/lfw_fold_accuracy.svg) | [PNG](accuracy/lfw_fold_accuracy.png) | [PDF](accuracy/lfw_fold_accuracy.pdf) |
| Accuracy | WIDER FACE matching & AP protocol | [SVG](accuracy/wider_protocol.svg) | [PNG](accuracy/wider_protocol.png) | [PDF](accuracy/wider_protocol.pdf) |
| Accuracy | WIDER PR curves + high-precision inset | [SVG](accuracy/wider_pr_curves.svg) | [PNG](accuracy/wider_pr_curves.png) | [PDF](accuracy/wider_pr_curves.pdf) |
| Accuracy | 50-class holdout `0.95` decisions | [SVG](accuracy/holdout_decisions.svg) | [PNG](accuracy/holdout_decisions.png) | [PDF](accuracy/holdout_decisions.pdf) |
| Accuracy | Accuracy, parity & audit evidence flow | [SVG](accuracy/validation_evidence.svg) | [PNG](accuracy/validation_evidence.png) | [PDF](accuracy/validation_evidence.pdf) |

## 606-Identity Model Report Catalog (`draw_model_accuracy_report.py`)

Used by the [606-Identity Model Report](../MODEL_ACCURACY_20261103.md). Source data: [model_accuracy_20261103/aggregate_metrics.json](model_accuracy_20261103/aggregate_metrics.json) · Manifest: [figure_manifest.json](model_accuracy_20261103/figure_manifest.json) · Historical snapshot: [quality_review.json](model_accuracy_20261103/quality_review.json).

| Description | PNG (400 dpi) | PDF | SVG |
| --- | --- | --- | --- |
| Descriptive metrics on each version's holdout | [PNG](model_accuracy_20261103/model_version_metrics.png) | [PDF](model_accuracy_20261103/model_version_metrics.pdf) | [SVG](model_accuracy_20261103/model_version_metrics.svg) |
| 606-identity `0.95` dispositions & 54-error breakdown | [PNG](model_accuracy_20261103/model606_threshold_outcomes.png) | [PDF](model_accuracy_20261103/model606_threshold_outcomes.pdf) | [SVG](model_accuracy_20261103/model606_threshold_outcomes.svg) |
| Per-identity fitting & holdout sample support | [PNG](model_accuracy_20261103/model606_sample_support.png) | [PDF](model_accuracy_20261103/model606_sample_support.pdf) | [SVG](model_accuracy_20261103/model606_sample_support.svg) |

## Built-in Quality Checks

Both scripts automatically verify text bounding-box fit, 100% glyph coverage, zero Matplotlib warnings, exact ten-fold mean arithmetic, monotonic recall, and agreement between integrated PR envelopes and reported AP.
