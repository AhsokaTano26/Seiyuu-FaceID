# 50 人物分類器最適化・デュアルバックボーン並列化記録（2026-10-27）

[English](CLASSIFIER_OPTIMIZATION.md) | [简体中文](CLASSIFIER_OPTIMIZATION.zh-CN.md) | [日本語](CLASSIFIER_OPTIMIZATION.ja.md)

## 要約

- **分類器探索**：3 分割（ソース連結成分非重複）で **50 候補**を比較したものの、勝者候補は過去ホールドアウトで後退（`98.29%` 対 `98.48%`）しレビュー数も増加（`65` 対 `40`）。**既存の配備済み分類器を維持しました。**
- **並列高速化**：**AdaFace IR101 + InsightFace R50** を並列実行（`runtime.parallel_backbones: true`、各 2 スレッド）することで、全 1,051 ホールドアウト切り出しの平均特徴抽出時間を **32.8% 短縮**（`77.61 → 52.12 ms`）、出力は**要素単位で完全一致**しました。

---

## 1. デュアルバックボーン並列化の効果

### 16 切り出し統制計測（macOS 26.6.2 ARM64・ORT 1.29.0）

| バックボーンあたりスレッド数 | 直列平均 | 並列平均 | 速度比 |
| --- | ---: | ---: | ---: |
| 1 | 101.31 ms | 56.40 ms | **1.80×** |
| **2（既定採用）** | **78.39 ms** | **54.22 ms** | **1.45×（-30.8%）** |
| 4 | 58.42 ms | 40.47 ms | 1.44× |

- 既定の 2 スレッド構成で P95 は `86.32 → 61.04 ms` に短縮し、48/48 サンプルが要素単位で一致しました。
- `configs/default.yaml` で `runtime.parallel_backbones: true` を有効化しています（旧設定は直列既定）。

### 全 1,051 ホールドアウト切り出し検証

| 指標（1,051 切り出し） | 直列 | 並列（`runtime.parallel_backbones: true`） |
| --- | ---: | ---: |
| 平均特徴抽出時間 | 77.61 ms | **52.12 ms（-32.8%）** |
| P95 特徴抽出時間 | 79.35 ms | **55.40 ms（-30.2%）** |
| Top-1 / Top-5 / Macro-F1（49 クラス） | 98.48% / 99.14% / 99.10% | **要素単位で完全一致** |
| 過去凍結アーカイブとの最大絶対差 | 特徴 `9.16e-7`・確率 `3.52e-6` | **完全一致** |

---

## 2. 50 候補分類器探索

5,115 件（50 人物）のうち開発プール `4,064` 件（2,513 ソース成分）で 3 分割 OOF 評価を実施（単一成分の 2 人物は学習専用、OOF 対象 4,062 件・48 クラス）。標準化 LR 36 + 非標準化 LR 8 + 成分等重み LR 6 の計 50 候補から勝者（`C=0.1`、`class_weight="balanced"`、AdaFace 重み `0.75`）を確定してからホールドアウトと比較しました。

| 評価範囲 | 既存分類器 | 探索勝者候補 |
| --- | ---: | ---: |
| 選定 OOF（seed `20261027`、`N = 4,062`） | 3,977（97.91%） | **3,986（98.13%）** |
| 第 2 分割 OOF（seed `20261028`、`N = 4,062`） | 3,981（98.01%） | **3,988（98.18%）** |
| **過去ホールドアウト Top-1（`N = 1,051`）** | **1,035（98.48%）** | 1,033（98.29%） |
| 成分マクロ平均精度 | **98.65%** | 98.36% |
| Macro-F1（49 クラス） | **99.10%** | 96.96% |
| 0.95 自動受け入れ（うち誤り） | **1,011**（4） | 986（4） |
| レビュー送り | **40** | 65 |

候補は既存 16 誤りを 1 件も修正せず 2 件の新規誤りを追加したため（10,000 回ブートストラップ 95% 区間 **-0.545〜0.000 pp**）、既存分類器を維持しました。

---

## 3. 再現コマンドと根拠

```bash
uv run --extra training python tools/optimize_classifier.py --output data/experiments/new-head-search
uv run python tools/benchmark_classifier.py --threads 1 2 4 --output data/experiments/new-speed.json
uv run python tools/evaluate.py --reextract
uv run pytest && uv run ruff check .
```

ローカル証拠：`data/experiments/classifier-search-20261027/`、`classifier_speed_20261027.json`、`runtime-parallel-20261027/`（131 テスト・Ruff 通過）。参考：[scikit-learn grouped CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)。
