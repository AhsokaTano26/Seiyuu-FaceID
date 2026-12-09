# 図表ソースと再現手順

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

全 22 点のドキュメント図表は**公開集計 JSON のみ**からプログラム生成され（推論・原画像読込なし）、**Comic Sans MS** + **Resource Han Rounded CN** のサンセリフ体で **SVG**・**300–400 dpi PNG**・**編集可能 PDF（`pdf.fonttype = 42`）** を出力します。

## 再現コマンド

```bash
# 1. アーキテクチャ・標準データセット図（19 点）
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_documentation_figures.py

# 2. 606 人物モデル評価図（3 点）
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_model_accuracy_report.py
```

## アーキテクチャ・標準データセット図一覧（[manifest.json](manifest.json)）

| 文書 | 内容 | SVG | PNG | PDF |
| --- | --- | --- | --- | --- |
| 技術アーキテクチャ | 識別・レビュー分岐 | [SVG](architecture/recognition_pipeline.svg) | [PNG](architecture/recognition_pipeline.png) | [PDF](architecture/recognition_pipeline.pdf) |
| 技術アーキテクチャ | SCRFD マルチスケールと NMS | [SVG](architecture/scrfd_detector.svg) | [PNG](architecture/scrfd_detector.png) | [PDF](architecture/scrfd_detector.pdf) |
| 技術アーキテクチャ | 5 点アライメント幾何 | [SVG](architecture/five_point_alignment.svg) | [PNG](architecture/five_point_alignment.png) | [PDF](architecture/five_point_alignment.pdf) |
| 技術アーキテクチャ | 色順・特徴融合・分類器 | [SVG](architecture/feature_fusion.svg) | [PNG](architecture/feature_fusion.png) | [PDF](architecture/feature_fusion.pdf) |
| 技術アーキテクチャ | オフライン学習・書き出し | [SVG](architecture/training_pipeline.svg) | [PNG](architecture/training_pipeline.png) | [PDF](architecture/training_pipeline.pdf) |
| 技術アーキテクチャ | 学習・ホールドアウト分割 | [SVG](architecture/data_split.svg) | [PNG](architecture/data_split.png) | [PDF](architecture/data_split.pdf) |
| 技術アーキテクチャ | FTZ/DAZ MXCSR ガード | [SVG](architecture/denormal_scope.svg) | [PNG](architecture/denormal_scope.png) | [PDF](architecture/denormal_scope.pdf) |
| 技術アーキテクチャ | Go HTTP・C ABI・C++ 責務 | [SVG](architecture/native_runtime.svg) | [PNG](architecture/native_runtime.png) | [PDF](architecture/native_runtime.pdf) |
| 技術アーキテクチャ | 並列バックボーン合流 | [SVG](architecture/inference_parallel.svg) | [PNG](architecture/inference_parallel.png) | [PDF](architecture/inference_parallel.pdf) |
| 技術アーキテクチャ | スロット・ゲート・キャンセル | [SVG](architecture/request_lifecycle.svg) | [PNG](architecture/request_lifecycle.png) | [PDF](architecture/request_lifecycle.pdf) |
| 技術アーキテクチャ | 資産検証・起動フロー | [SVG](architecture/model_startup.svg) | [PNG](architecture/model_startup.png) | [PDF](architecture/model_startup.pdf) |
| 精度報告 | 3 タスクの独立評価 | [SVG](accuracy/benchmark_tasks.svg) | [PNG](accuracy/benchmark_tasks.png) | [PDF](accuracy/benchmark_tasks.pdf) |
| 精度報告 | LFW 10 分割手順 | [SVG](accuracy/lfw_protocol.svg) | [PNG](accuracy/lfw_protocol.png) | [PDF](accuracy/lfw_protocol.pdf) |
| 精度報告 | LFW 正誤・検出漏れ内訳 | [SVG](accuracy/lfw_errors.svg) | [PNG](accuracy/lfw_errors.png) | [PDF](accuracy/lfw_errors.pdf) |
| 精度報告 | LFW 折別精度 | [SVG](accuracy/lfw_fold_accuracy.svg) | [PNG](accuracy/lfw_fold_accuracy.png) | [PDF](accuracy/lfw_fold_accuracy.pdf) |
| 精度報告 | WIDER マッチング・AP 手順 | [SVG](accuracy/wider_protocol.svg) | [PNG](accuracy/wider_protocol.png) | [PDF](accuracy/wider_protocol.pdf) |
| 精度報告 | WIDER PR 曲線（高精拡大付き） | [SVG](accuracy/wider_pr_curves.svg) | [PNG](accuracy/wider_pr_curves.png) | [PDF](accuracy/wider_pr_curves.pdf) |
| 精度報告 | 50 クラスホールドアウト判定 | [SVG](accuracy/holdout_decisions.svg) | [PNG](accuracy/holdout_decisions.png) | [PDF](accuracy/holdout_decisions.pdf) |
| 精度報告 | 精度・一致性・監査フロー | [SVG](accuracy/validation_evidence.svg) | [PNG](accuracy/validation_evidence.png) | [PDF](accuracy/validation_evidence.pdf) |

## 606 人物評価報告図一覧（[figure_manifest.json](model_accuracy_20261103/figure_manifest.json)）

| 内容 | PNG（400 dpi） | PDF | SVG |
| --- | --- | --- | --- |
| 各モデルのホールドアウト指標 | [PNG](model_accuracy_20261103/model_version_metrics.png) | [PDF](model_accuracy_20261103/model_version_metrics.pdf) | [SVG](model_accuracy_20261103/model_version_metrics.svg) |
| 606 人物 0.95 判定と 54 誤り内訳 | [PNG](model_accuracy_20261103/model606_threshold_outcomes.png) | [PDF](model_accuracy_20261103/model606_threshold_outcomes.pdf) | [SVG](model_accuracy_20261103/model606_threshold_outcomes.svg) |
| 606 人物サンプル数分布 | [PNG](model_accuracy_20261103/model606_sample_support.png) | [PDF](model_accuracy_20261103/model606_sample_support.pdf) | [SVG](model_accuracy_20261103/model606_sample_support.svg) |

テキスト境界・グリフ網羅・警告ゼロ・PR 積分と AP の一致を自動検証しています。
