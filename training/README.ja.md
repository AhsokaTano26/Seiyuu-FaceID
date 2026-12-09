# 分類器の学習・最適化ガイド

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

現在の分類器は、凍結された **AdaFace IR101 + InsightFace R50** の融合特徴量に対する多項ロジスティック回帰（`C=1`、クラス重み balanced、シード `20261014`）です。学習には `scikit-learn 1.9.1` を使用しますが、推論ランタイムは NumPy と ONNX Runtime のみで動作します。

## 既定 50 人物分類器の再現

ソースグループ非重複の凍結特徴量はローカルの `data/training/` に保存されています（学習 3,574 + 検証 490 = 4,064 件で学習、ホールドアウト 1,051 件は除外）。

```bash
# 1. 分類器を学習（新規パスに出力し、models/selected/ は上書きしません）
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# 2. 保存特徴量で評価
uv run python tools/evaluate.py

# 3. 整列済み切り出しから再抽出し、ONNX 推論の一致を確認
uv run python tools/evaluate.py --reextract
```

> [!TIP]
> 新規写真や人物を追加する場合は、Streamlit UI でラベルをレビューし、新しいデータ分割を作成してから再学習してください。新しい `classifier.npz` の配備は別手順です。

## 候補ヘッド比較とバックボーン計測

```bash
# 3 分割（ソース連結成分非重複）で 50 通りの固定設定を比較
uv run --extra training python tools/optimize_classifier.py --output data/experiments/head-search

# バックボーンのスレッド数ごとの速度を比較
uv run python tools/benchmark_classifier.py --threads 1 2 4 --output data/experiments/backbone-speed.json
```

### 探索プロトコルと注意点

- **選定基準**：3 分割 OOF の統合 Top-1 → テスト付きクラスの Macro-F1 → Log Loss の順に評価します（単一連結成分の人物は学習専用とし OOF 指標から除外）。
- **ホールドアウトでの再調整なし**：勝者設定の `classifier.npz` を確定・保存してから、第 2 開発分割と過去テスト集合で比較します。
- **過去テスト再利用の注意**：50 人物の過去テスト集合は初期モデル選定で再利用されているため、独立した汎化性能の推定には新規テスト集合が必要です。2026-10-27 の探索では候補が過去テストで後退したため既存ヘッドを維持し、デュアルバックボーン並列化で高速化しました（[分類器最適化報告](../docs/CLASSIFIER_OPTIMIZATION.ja.md)）。
- **606 人物公開版**：独立した凍結データセットと分類器を使用します（[606 人物評価報告](../docs/MODEL_ACCURACY_20261103.ja.md)）。
