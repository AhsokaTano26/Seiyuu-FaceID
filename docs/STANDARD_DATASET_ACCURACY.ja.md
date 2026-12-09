# 標準データセット精度評価報告（LFW・WIDER FACE）

[English](STANDARD_DATASET_ACCURACY.md) | [简体中文](STANDARD_DATASET_ACCURACY.zh-CN.md) | [日本語](STANDARD_DATASET_ACCURACY.ja.md)

**評価日**：2026-10-28 · **環境**：Apple M4 Pro / 24 GiB（macOS ARM64・FTZ/DAZ オフ）

## 要約

**LFW 公式全 6,000 ペア**・**WIDER FACE 検証全 3,226 枚**・**声優 50 クラス過去ホールドアウト 1,051 枚**を Python / C++ の両実装で独立実行し、第三者参照再計算を通過しました。**全タスクで Python と C++ の指標は完全一致しました。**

| 評価項目 | タスク | Python | C++ |
| --- | --- | ---: | ---: |
| **LFW（6,000 ペア・10 分割）** | デュアルバックボーン本人認証 | **99.13%** | **99.13%** |
| **WIDER FACE Easy（全検証）** | SCRFD 検出 AP（×100） | **85.49** | **85.49** |
| **WIDER FACE Medium（全検証）** | SCRFD 検出 AP（×100） | **79.48** | **79.48** |
| **WIDER FACE Hard（全検証）** | SCRFD 検出 AP（×100） | **48.84** | **48.84** |
| **声優 50 クラスホールドアウト** | 閉集合 Top-1 分類 | **98.48%** | **98.48%** |

速度・メモリ計測は [標準データセット性能ベンチマーク](STANDARD_DATASET_BENCHMARK.ja.md) を参照してください。

![3つの独立した評価タスクと指標](figures/accuracy/benchmark_tasks.svg)

---

## 1. LFW 全 6,000 ペア 10 分割認証

公式 `pairs.txt`（`SHA-256: ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592`、7,701 枚）を使用。検出失敗 10 枚に関わる **18 ペアはすべて誤り**として全 6,000 ペアを分母に維持しました。

![LFW 10 分割評価プロトコル](figures/accuracy/lfw_protocol.svg)

| 特徴量 | 正解 / 6,000 | 10 分割平均 | 折間標準偏差 |
| --- | ---: | ---: | ---: |
| AdaFace IR101 | 5,949 | 99.15% | 0.62 pp |
| InsightFace R50 | 5,948 | 99.13% | 0.60 pp |
| **デュアルバックボーン融合（本番）** | **5,948** | **99.13%** | **0.60 pp** |

内訳：`TP = 2,956`、`TN = 2,992`、`FP = 1`、`FN = 33`、検出漏れ `18` ペア。

![LFW 折別認証精度と平均](figures/accuracy/lfw_fold_accuracy.svg)

![LFW 6,000 ペア判定内訳](figures/accuracy/lfw_errors.svg)

---

## 2. WIDER FACE 全検証セット検出 AP（3,226 枚）

現行配備パラメータ（`det_500m.onnx`、`640×640`、長辺 `1920`、スコア ≥ `0.50`、NMS `0.40`、保持 `16,264` 矩形）で公式規則（`IoU ≥ 0.5`・1,000 段階 PR）により算出。

![WIDER FACE 公式プロトコル](figures/accuracy/wider_protocol.svg)

| 難易度 | AP（×100） | 最大再現率 |
| --- | ---: | ---: |
| **Easy** | **85.49** | 85.95% |
| **Medium** | **79.48** | 79.80% |
| **Hard** | **48.84** | 49.08% |

![WIDER FACE PR 曲線と高精領域拡大図](figures/accuracy/wider_pr_curves.svg)

---

## 3. 声優 50 クラスホールドアウト再推論（1,051 枚）

Python・C++ ともに Top-1 **98.48%**（1,035/1,051）、Top-5 **99.14%**、0.95 自動受け入れ `1,011`（誤り `4`）、レビュー `40`（最大確率差 `3.58e-7`）。

![声優 50 クラスホールドアウト判定分解](figures/accuracy/holdout_decisions.svg)

---

## 4. 一致性監査と根拠

LFW 全 7,701 枚で最大特徴差 `2.98e-8`・最大ペア距離差 `4.77e-7`・6,000/6,000 ペア完全一致。独立参照再計算（`KFold`・[WiderFace-Evaluation](https://github.com/wondervictor/WiderFace-Evaluation/blob/53474e0d35ecdd019052d4fff0813ea4037bd0cd/evaluation.py)）も全項目通過。

![検証根拠フロー](figures/accuracy/validation_evidence.svg)

| 根拠 | SHA-256 |
| --- | --- |
| WIDER 公式評価ツール | `1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a` |
| 入力マニフェスト | `2b959830a950424206a6f439d3c3ab5e744fd1a6c2d5520bb9eaa52369396799` |
| 最終精度結果（`accuracy.json`） | `6d83a994faece8300fdba89e4e23dcb310c50de12703ba6a6d53106f9d104ec5` |

図は [draw_documentation_figures.py](../tools/draw_documentation_figures.py) で生成（[図表説明](figures/README.ja.md)）。
