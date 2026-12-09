# モデルバンドルと利用条件

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

モデル重み（約 416 MiB）は Git に含まれておらず、[GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases) から別途配布されます。推論時に PyTorch や scikit-learn は**不要**です。

## クイックダウンロード

```bash
# 固定版モデルバンドルを取得して SHA-256 検証（Python 3.11+ が必要）
python3 tools/fetch_models.py

# 取得済みアーカイブをオフラインで展開・検証する場合
python3 tools/fetch_models.py --archive /path/to/models.tar.gz
```

## ディレクトリ構成

```text
models/
├── det_500m.onnx                    # SCRFD 顔検出器（InsightFace buffalo_sc v0.7）
└── selected/
    ├── adaface_ir101.onnx           # 凍結 AdaFace IR101 / WebFace12M バックボーン
    ├── w600k_r50.onnx               # 凍結 R50 バックボーン（InsightFace buffalo_m v0.7）
    ├── classifier.npz               # StandardScaler + ロジスティック回帰重み・人物一覧
    ├── manifest.json                # 取得元 URL と SHA-256（起動時に検証）
    ├── MODEL_CARD.md                # モデルの適用範囲と由来
    ├── ADAFACE_LICENSE              # 上流 AdaFace の MIT ライセンス表記
    ├── evaluation.json              # 任意：ホールドアウト評価根拠
    ├── holdout_scores.npz           # 任意：ホールドアウトスコア記録
    └── runtime_verification.json    # 任意：ONNX 再抽出の一致検証記録
```

環境を移行する際は `models/selected/` 配下のファイルをそのまま保持してください。

## モデル構成と前処理仕様

| ファイル | 上流ソース | 入力仕様 | 出力・後処理 |
| --- | --- | --- | --- |
| `det_500m.onnx` | [InsightFace buffalo_sc v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip) | 最大 `640×640` へリサイズ | 顔矩形、検出スコア、5 点ランドマーク |
| `selected/adaface_ir101.onnx` | [AdaFace 公式重み](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view) / [リポジトリ](https://github.com/mk-minchul/AdaFace) | BGR NCHW `112×112`、`(pixel/255 - 0.5) / 0.5` | 512 次元単位ベクトル |
| `selected/w600k_r50.onnx` | [InsightFace buffalo_m v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) | RGB NCHW `112×112`、`pixel/127.5 - 1` | 512 次元特徴量（実行時に L2 正規化） |
| `selected/classifier.npz` | ローカル学習 | `[AdaFace, R50] / √2`（1024 次元） | float32 標準化 + 安定化多項 Softmax によるクラス確率 |

## モデル版一覧

| バージョン | 人物数 | 備考 |
| --- | ---: | --- |
| 既定ローカルバンドル・`release/model-source.json` | 50 | CI および `tools/fetch_models.py` の既定版 |
| 公開版 `models-5cc19e9d5b1a30aa` | 606 | 別データセット・別公開版。詳細は [606 人物評価報告](../docs/MODEL_ACCURACY_20261103.ja.md) |

バンドルを切り替える際は、分類器の SHA-256 と `manifest.json` を確認してください。

## 上流ライセンス条件

- **プロジェクトコード**：MIT ライセンス（[LICENSE](../LICENSE)）。
- **AdaFace（`adaface_ir101.onnx`）**：上流の MIT 表記を `selected/ADAFACE_LICENSE` に保持しています。
- **InsightFace（`det_500m.onnx`、`w600k_r50.onnx`）**：コードは MIT ライセンスですが、公開されている事前学習済み重みは上流規約により**非商用研究用途限定**です。本リポジトリの MIT ライセンスは上流の利用制限を変更しません。
