# 606 人物公式モデル精度評価報告（`models-5cc19e9d5b1a30aa`）

[English](MODEL_ACCURACY_20261103.md) | [简体中文](MODEL_ACCURACY_20261103.zh-CN.md) | [日本語](MODEL_ACCURACY_20261103.ja.md)

**報告日**：2026-11-03（学習完了：2026-11-03 03:06:50 UTC+8）

## 要約

| 指標（606 人物ホールドアウト、`N = 8,759`） | 結果 |
| --- | ---: |
| **Top-1 精度** | **99.38%**（8,705 / 8,759） |
| **Top-5 命中率** | **99.63%**（8,727 / 8,759） |
| **Macro-F1 / 均衡精度** | **99.16%** / **99.34%** |
| **自動受け入れ精度（`p ≥ 0.95`）** | **99.83%**（8,578 / 8,593） |
| **自動受け入れカバー率（`p ≥ 0.95`）** | **98.10%**（8,593 / 8,759） |
| **誤自動受け入れ** | **15 件**（テスト全体の 0.17%） |

> [!IMPORTANT]
> 本指標は検出・品質通過済みの既知人物単顔切り出しと**フォルダ由来ラベル**との一致率です。全画像の個別目視確認は未実施であり、任意のユーザー写真や未知人物に対する実用成功率を保証するものではありません。

---

## 1. 対象モデルとチェックサム

モデル版は必ず **Release タグと分類器 SHA-256** で識別してください（旧 `v0.1.0` およびワークスペースの `models/selected/classifier.npz` は 50 人物版のままです）。

| 項目 | 本報告の 606 人物公式モデル | 過去 50 人物参考モデル |
| --- | --- | --- |
| **Release** | [`models-5cc19e9d5b1a30aa`](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-5cc19e9d5b1a30aa) | [`models-ca1a34fb7a63a38f`](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-ca1a34fb7a63a38f) |
| **組み込み人物数** | **606**（全 606 人物にテストあり） | **50**（49 人物にテストあり） |
| **実学習顔数** | 49,858 | 4,064 |
| **ホールドアウト顔数** | 8,759 | 1,051 |
| **構成** | 凍結 AdaFace IR101 + R50 → StandardScaler + 多項ロジスティック回帰 | 同構成・別人物集合 |
| **分類器 SHA-256** | `b0121a7e86d4d100b1b6c419fa2832aeddd14cb69908b62e75de7b3cf6eeb381` | `c9dcffea88abfb014bb62651412b3ce818cf0e6fa8c52c494caaebe5b08b45be` |
| **配備 `model_id`** | `b929a36dce6a6d3a29aa17b87f0685b5faea31538d993a7ae761d7bfb2baa582` | — |

---

## 2. データ処理と学習定義

元の FP32 デュアルバックボーンを維持し、`StandardScaler + LogisticRegression(C=1, class_weight="balanced", max_iter=1500)`（シード `20261014`、分割シード `20261103`）で学習しました。単顔・検出スコア ≥ `0.8`・短辺 ≥ `48 px`・鮮明度 ≥ `20.0` を満たし、SHA-256 および知覚ハッシュ（ハミング距離 ≤ `4`）による重複・交差ラベル成分を除外し、10 成分以上の 606 人物を残しています。

| 処理段階 | 件数 | 備考 |
| --- | ---: | --- |
| 候補人物数 | 667 | ルール適用・別名統合後 |
| 入力原画像 | 258,670 | 枚 |
| 前処理除外 | 197,907 | 複数顔・顔なし・低信頼度・品質不合格・読込失敗 |
| 重複除去前の単顔 | 60,763 | — |
| 完全重複 / 交差重複 / 成分不足除外 | 749 / 1,033 / 364 | 顔レコード |
| **最終プール** | **58,617** | **606 人物** |
| → **実学習プール（学習 + 検証）** | **49,858** | `41,067 + 8,791` |
| → **ホールドアウトテスト** | **8,759** | 学習および件数統計から除外 |

人物別の実学習件数は [TRAINING_SAMPLES.csv](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/download/models-5cc19e9d5b1a30aa/TRAINING_SAMPLES.csv) を参照してください。

---

## 3. 精度比較と過去参考値

> [!NOTE]
> 50 人物版と 606 人物版は人物集合・テストデータ・ラベル確認状況が異なり、**同一条件での精度向上を示すものではありません**。

| 指標 | 過去 50 人物（`N = 1,051`） | 本 606 人物（`N = 8,759`） |
| --- | ---: | ---: |
| Top-1 精度 | 98.48%（1,035 / 1,051） | **99.38%（8,705 / 8,759）** |
| Top-1 誤り数 | 16 | 54 |
| Top-5 命中率 | 99.14%（1,042 / 1,051） | **99.63%（8,727 / 8,759）** |
| Macro-F1（49 vs 606 クラス） | 99.10% | **99.16%** |
| 均衡精度（マクロ平均再現率） | 99.12% | **99.34%** |
| 0.95 自動受け入れ精度 | 99.60%（1,007 / 1,011） | **99.83%（8,578 / 8,593）** |
| 0.95 自動受け入れカバー率 | 96.19%（1,011 / 1,051） | **98.10%（8,593 / 8,759）** |
| 正常自動返却率（全テスト比） | 95.81%（1,007 / 1,051） | **97.93%（8,578 / 8,759）** |
| 誤受け入れ / レビュー送り | 4 / 40 | **15 / 166** |

![図 1：50 人物版と 606 人物版それぞれのホールドアウト指標](figures/model_accuracy_20261103/model_version_metrics.png)

*図 1：0–100% 軸による各版の独立指標（しきい値 0.95）。[PDF](figures/model_accuracy_20261103/model_version_metrics.pdf) · [SVG](figures/model_accuracy_20261103/model_version_metrics.svg)。*

---

## 4. しきい値 `0.95` の内訳

| 判定区分 | Top-1 正解 | Top-1 誤り | 合計 |
| --- | ---: | ---: | ---: |
| 自動受け入れ（`p ≥ 0.95`） | 8,578 | **15** | 8,593（98.10%） |
| 人手レビュー送り（`p < 0.95`） | 127 | **39** | 166（1.90%） |
| **合計** | **8,705（99.38%）** | **54（0.62%）** | **8,759（100%）** |

54 件の Top-1 誤りのうち **39 件（72.22%）**がレビュー送りとなり、**15 件（27.78%、テスト全体比 0.17%）**が誤って自動受け入れされました。

![図 2：606 人物モデルの 0.95 判定内訳と 54 件の誤り分解](figures/model_accuracy_20261103/model606_threshold_outcomes.png)

*図 2：(a) 全 8,759 件の判定内訳、(b) Top-1 誤り 54 件の内訳。[PDF](figures/model_accuracy_20261103/model606_threshold_outcomes.pdf) · [SVG](figures/model_accuracy_20261103/model606_threshold_outcomes.svg)。*

---

## 5. 人物別サンプル数分布

| 人物あたり件数 | 最小 | 中央値 | 最大 |
| --- | ---: | ---: | ---: |
| 実学習顔数 | 8 | **49** | 1,483 |
| ホールドアウト顔数 | 2 | **8** | 244 |

606 人物中 **208 人物（34.32%）はテスト 5 枚以下**、**353 人物（58.25%）は 10 枚以下**であり、少サンプル人物の安定性には追加検証が必要です。

![図 3：606 人物モデルの学習・テスト件数分布](figures/model_accuracy_20261103/model606_sample_support.png)

*図 3：人物あたり顔数区間ごとの人物数。[PDF](figures/model_accuracy_20261103/model606_sample_support.pdf) · [SVG](figures/model_accuracy_20261103/model606_sample_support.svg)。*

---

## 6. 結論の適用範囲

1. フォルダ名由来の真値であり、全枚数の個別目視確認は未実施です。
2. 同一写真集・連写のソース完全独立性は未証明です。
3. テスト入力は単顔・スコア ≥ `0.8`・品質通過済みの切り出しであり、本番の検出失敗・複数顔・不鮮明画像は含みません。
4. 閉集合評価であり、未知人物やキャラクター画像の棄却性能は未校正です。
5. 50 人物版との同一条件比較には共通の目視確認済みテスト集合が必要です。

---

## 7. 根拠と図の再現

| ファイル | 用途 |
| --- | --- |
| [aggregate_metrics.json](figures/model_accuracy_20261103/aggregate_metrics.json) | 公開集計値と根拠ハッシュ |
| [figure_manifest.json](figures/model_accuracy_20261103/figure_manifest.json) | スクリプト・フォント・図ハッシュ |
| [quality_review.json](figures/model_accuracy_20261103/quality_review.json) | 過去の品質確認記録 |
| [606 人物 Release](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-5cc19e9d5b1a30aa) | モデルアーカイブ・チェックサム・`TRAINING_SAMPLES.csv` |
| [50 人物最適化報告](CLASSIFIER_OPTIMIZATION.ja.md) · [N150 実機報告](N150_BENCHMARK.ja.md) | 過去 50 人物版記録 |

```bash
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_model_accuracy_report.py
```

[draw_model_accuracy_report.py](../tools/draw_model_accuracy_report.py) は集計 JSON のみを読み込み、**Comic Sans MS**・**Resource Han Rounded CN** で 400 dpi PNG / PDF / SVG を出力します。
