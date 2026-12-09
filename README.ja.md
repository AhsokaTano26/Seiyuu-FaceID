<div align="center">

# Seiyuu FaceID

**クラウド依存ゼロのローカル CPU 顔検出・声優人物識別システム**

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

[![CI](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml/badge.svg)](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/docker/v/tano26/seiyuu-faceid?label=Docker%20Hub&sort=semver)](https://hub.docker.com/r/tano26/seiyuu-faceid)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.29.0-005CED)](models/README.ja.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[クイックスタート](#-クイックスタート) · [仕組み](#-仕組み) · [モデルとベンチマーク](#-モデル版とベンチマーク) · [HTTP API](#-http-api) · [配備方法](#-配備方法の比較) · [ドキュメント一覧](docs/README.ja.md)

</div>

---

**Seiyuu FaceID** は、**SCRFD + AdaFace IR101 + InsightFace R50 + StandardScaler + ロジスティック回帰** を用いたセルフホスト型の顔検出・教師あり人物識別システムです。すべての推論は ONNX Runtime を通じてローカル CPU 上で完結し、GPU・推論時 PyTorch・外部 API は不要です。

## ✨ 主な特長

- **完全ローカル・オフライン動作**：検出、5点アライメント、2つの凍結バックボーンによる特徴抽出、分類まですべて手元の CPU で完結。
- **高精度なデュアルバックボーン融合**：**AdaFace IR101** と **InsightFace R50** の埋め込みを融合（50人物ホールドアウト Top-1 `98.48%`、606人物公開版 Top-1 `99.38%`、LFW `99.13%`）。
- **本番対応 HTTP API**：**Python (FastAPI)** 版とネイティブ **C++ / Go** 版を提供。Bearer 認証、アップロード検証、バッチ推論、`/docs` Swagger UI、同一ホスト向け高速顔有無検出（`/api/v1/detect`）に対応。
- **Web UI と CLI を同梱**：Streamlit UI で原画像管理・人手レビュー・識別を実行でき、CLI による単体・一括処理にも対応。
- **柔軟な配備構成**：**Docker Compose**（`linux/amd64` / `linux/arm64`）、**Python + systemd**、**C++/Go + systemd** をサポートし、**Intel N150（6W / 8 GB）** 向けの省電力・高速プリセットも用意。

---

## 🚀 クイックスタート

> [!NOTE]
> モデル重み（約 416 MiB）は Git に含まれていません。初回のみ `python3 tools/fetch_models.py` を実行すると、GitHub Releases から固定モデルを取得して SHA-256 検証を行います（Python 3.11+ が必要）。

### 方法 1：ローカル Python で実行（Web UI / CLI / HTTP API）

前提：[uv](https://docs.astral.sh/uv/) と Python 3.12+。

```bash
# 1. リポジトリを取得し依存関係をインストール
git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git
cd Seiyuu-FaceID
uv sync --locked --extra api --extra web --extra dev

# 2. モデルバンドルを models/ に取得・検証
python3 tools/fetch_models.py

# 3. 用途に応じて起動
uv run streamlit run app.py                                                       # Web UI（レビュー・識別）
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000  # HTTP API + /docs
uv run python tools/recognize.py path/to/photo.jpg                                # CLI 単体識別
uv run python tools/batch_recognize.py path/to/photos                             # CLI フォルダ一括識別
```

HTTP API 起動後、`http://127.0.0.1:8000` で簡易テストページ、`http://127.0.0.1:8000/docs` で Swagger UI を利用できます。

### 方法 2：Docker Compose で起動（サーバー推奨）

前提：Docker Engine と Docker Compose v2。

```bash
# 1. モデルを取得し .env を作成
python3 tools/fetch_models.py
cp deploy/.env.example .env && chmod 600 .env

# 2. ランダムな API キーを生成して .env に設定
sed -i.bak "s/^SEIYUU_FACEID_API_KEY=.*/SEIYUU_FACEID_API_KEY=$(openssl rand -hex 32)/" .env && rm -f .env.bak

# 3. イメージを取得して起動・疎通確認
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# -> {"status":"ready"}
```

オフライン環境での配備、Intel N150 最適化、Docker なしの systemd 配備については [配備方法の比較](#-配備方法の比較) を参照してください。

---

## 🧠 仕組み

```mermaid
flowchart LR
    A["入力画像\n(JPEG / PNG / WebP)"] --> B["SCRFD 検出器\n(det_500m.onnx)"]
    B --> C["品質ゲート\n(サイズ ≥ 48px, 鮮明度 ≥ 20)"]
    C -->|通過| D["5点アライメント\n(112×112)"]
    C -->|不合格| R1["status: review\n(quality_rejected)"]
    D --> E1["AdaFace IR101\n(512次元単位ベクトル)"]
    D --> E2["InsightFace R50\n(512次元単位ベクトル)"]
    E1 --> F["連結して ÷ √2\n(1024次元)"]
    E2 --> F
    F --> G["StandardScaler +\nロジスティック回帰"]
    G -->|"p ≥ 0.95"| H["status: recognized\n(人物名 + 上位候補)"]
    G -->|"p < 0.95"| R2["status: review\n(low_probability + 上位候補)"]
```

1. **検出と品質ゲート**：SCRFD が顔矩形と 5 点ランドマークを検出します。小さすぎる顔や不鮮明な顔は `review`（`quality_rejected`）となります。
2. **デュアルバックボーン並列推論**：整列後の `112×112` 画像を **AdaFace IR101** と **InsightFace R50** で並列処理します（既定設定は `runtime.parallel_backbones: true`、各バックボーン 2 スレッド）。
3. **特徴融合と分類**：単位ベクトルを `(AdaFace, R50)` 順に連結し `√2` で除算した後、標準化と多項ロジスティック回帰でスコアを算出します。
4. **しきい値判定**：スコアは組み込み人物集合内のクラス確率です。既定しきい値 `0.95` 以上で `recognized`、未満は候補一覧付きの `review` を返します。

> [!IMPORTANT]
> クラス確率は学習済み人物集合内の閉集合確率です。未知人物やキャラクター画像の棄却性能は別途検証が必要です。

---

## 📊 モデル版とベンチマーク

### 学習済みモデルバンドル

| モデルバンドル | 人物数 | 実学習顔数 | ホールドアウト顔数 | Top-1 精度 | 備考 |
| --- | ---: | ---: | ---: | ---: | --- |
| 既定ローカル `models/selected/`・CI 固定元 | 50 | 4,064 | 1,051 | **98.48%**（1,035/1,051） | Top-5 `99.14%`、Macro-F1 `99.10%`（テスト付き 49 人物）。過去ホールドアウト比較で選定。 |
| 公開版 [`models-5cc19e9d5b1a30aa`](docs/MODEL_ACCURACY_20261103.ja.md) | 606 | 49,858 | 8,759 | **99.38%**（8,705/8,759） | フォルダ由来ラベル（全枚数の個別目視確認は未実施）。別データセット・別報告。 |

稼働中のモデルは `GET /v1/model` と分類器 SHA-256 チェックサムで確認してください。詳細は [606人物評価報告](docs/MODEL_ACCURACY_20261103.ja.md) と [50人物履歴最適化報告](docs/CLASSIFIER_OPTIMIZATION.ja.md) を参照してください。

### 公開データセット・実機ベンチマーク

| 評価項目 | 対象範囲 | 結果 | 報告 |
| --- | --- | --- | --- |
| **LFW 認証** | 全 6,000 ペア（10 分割・融合特徴） | **99.13%** | [標準データセット精度](docs/STANDARD_DATASET_ACCURACY.ja.md) |
| **WIDER FACE 検出** | 検証全 3,226 枚（SCRFD） | Easy **85.49** / Medium **79.48** / Hard **48.84** AP（×100） | [標準データセット精度](docs/STANDARD_DATASET_ACCURACY.ja.md) |
| **M4 Pro 実行比較** | 固定 756 枚（LFW/WIDER）、計測 9,072 リクエスト | ネイティブ C++/Go の完全識別平均時間が **1.8%–2.7%** 短縮 | [標準データセット性能](docs/STANDARD_DATASET_BENCHMARK.ja.md) |
| **Intel N150 + 8 GB (Linux)** | 4C/4T 6W 実機 — Python プリセット・ネイティブ FTZ/DAZ | Python 省 CPU 設定：CPU 時間 **-34.4%**（レイテンシ +37.9%）。ネイティブ FTZ/DAZ：**約 0.68 秒/件**、Top-1 **98.48%** 維持 | [N150 実機報告](docs/N150_BENCHMARK.ja.md) |

---

## 🔌 HTTP API

| メソッド | パス | 認証 | 用途 |
| --- | --- | :---: | --- |
| `GET` | `/health`、`/ready` | 不要 | プロセス稼働・モデル準備状態の確認 |
| `GET` | `/v1/model` | 必要 | ロード済みモデル ID、人物一覧、既定値、アップロード制限 |
| `POST` | `/api/v1/detect` | 必要 + ローカル/CIDR | 同一ホスト向け高速顔有無検出（`has_face`、`face_count`、`faces`） |
| `POST` | `/v1/detect` | 必要 | 検出矩形、スコア、5 点ランドマーク |
| `POST` | `/v1/recognize` | 必要 | 単一画像の顔検出・人物識別 |
| `POST` | `/v1/recognize/batch` | 必要 | 送信順のバッチ識別（最大 8 枚） |

```bash
# 単一画像の識別
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

# 同一ホスト向け高速顔検出（既定：上限 2,000 万画素、タイムアウト 5 秒）
curl --fail-with-body 'http://127.0.0.1:8000/api/v1/detect?score_threshold=0.7' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

- **認証**：`SEIYUU_FACEID_API_KEY` を設定すると、`/v1/*` と `/api/v1/detect` に `Authorization: Bearer <キー>` が必須になります。
- **仕様**：全フィールドとエラーコードは [API ガイド](docs/API.ja.md)、検出用 [OpenAPI 定義](docs/detect.openapi.yaml)、Python 版 `/docs` を参照してください。

---

## 🚢 配備方法の比較

| 配備方式 | 向いている用途 | ランタイム | `/docs` UI | ガイド |
| --- | --- | --- | :---: | --- |
| **Docker Compose** | 標準 Linux サーバーでの最速導入（`amd64`/`arm64`・完全オフライン対応） | Python + FastAPI + ORT | あり | [Docker・オフライン配備](docs/DEPLOY_LINUX.ja.md) |
| **Python + systemd** | Docker なしの Debian/Ubuntu サーバー | Python + uv + systemd | あり | [Python/systemd 配備](docs/DEPLOY_NATIVE_LINUX.ja.md) |
| **C++ / Go + systemd** | Intel N150 等の省電力 x86_64（`--flush-denormals` 対応）や Python レス運用 | ネイティブ C++17 + Go + systemd | なし | [C++/Go ネイティブ配備](docs/NATIVE_CPP_GO.ja.md) |
| **Intel N150 プリセット** | 4 コア 6W 機向けの CPU・レイテンシ調整 | `configs/n150.yaml` / `compose.n150.yaml` | ランタイム依存 | [Intel N150 ガイド](docs/N150.ja.md) |

- **コンテナイメージ**：Docker Hub [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid)（`linux/amd64` / `linux/arm64`）。
- **CI 配備アーカイブ**：GitHub Actions Artifacts に `docker` / `python` / `native-linux-amd64` を出力。
- **モデル配布**：検証済み学習件数・SHA-256 付きのモデルアーカイブを [GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases) で公開。

### 🤖 AI エージェント向け配備プロンプト

以下のプロンプトをコーディングエージェント（Antigravity / Claude Code / Codex / Cursor 等）へそのまま貼り付けて利用できます：

```text
このリポジトリの配備ガイド（docs/DEPLOY_LINUX.ja.md、docs/DEPLOY_NATIVE_LINUX.ja.md、docs/NATIVE_CPP_GO.ja.md、docs/N150.ja.md）に従い、このマシンへ Seiyuu-FaceID を配備してください：
1. OS・CPU アーキテクチャ（uname -m）・メモリ・Docker/Compose または systemd の有無を確認し、最適な構成を選定する（既定は Docker Compose、Intel N150 等の省電力 x86_64 では N150 プリセットまたはネイティブ C++/Go 版を検討）。
2. `python3 tools/fetch_models.py` でモデルを取得・SHA-256 検証し、`openssl rand -hex 32` で生成した `SEIYUU_FACEID_API_KEY` を `.env`（権限 600、コミット・平文出力禁止）へ設定してサービスを起動する。
3. `/ready` が 200、認証付き `/v1/model` が成功、認証なし `/v1/recognize` が 401 を返すことを確認し、待ち受けアドレスと稼働状態を報告する。
```

---

## 🛠️ 学習・評価・開発

過去の 50 人物データプールは 5,115 件（学習/検証/テスト = `3,574 / 490 / 1,051`）で、最終分類器は上位 2 分割の `4,064` 件で学習されています。未分類写真は無ラベルのまま保持し、キャラクター画像は実在人物の学習データから除外します。

```bash
# 分類器の再現学習（新規パスに出力し models/selected/ は上書きしません）
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# 保存特徴量または切り出し再抽出による評価
uv run python tools/evaluate.py
uv run python tools/evaluate.py --reextract

# テストと静的検査
uv run pytest
uv run ruff check .
```

詳細は [データ構成ガイド](data/README.ja.md) と [学習ガイド](training/README.ja.md) を参照してください。

---

## 📚 ドキュメント一覧

| カテゴリ | ドキュメント |
| --- | --- |
| 総合ドキュメント索引 | [docs/README.ja.md](docs/README.ja.md) |
| HTTP API 仕様 | [docs/API.ja.md](docs/API.ja.md) · [detect.openapi.yaml](docs/detect.openapi.yaml) |
| 技術アーキテクチャ | [docs/TECHNICAL_ARCHITECTURE.ja.md](docs/TECHNICAL_ARCHITECTURE.ja.md) |
| 配備ガイド | [Docker / オフライン](docs/DEPLOY_LINUX.ja.md) · [Python/systemd](docs/DEPLOY_NATIVE_LINUX.ja.md) · [C++/Go ネイティブ](docs/NATIVE_CPP_GO.ja.md) · [Intel N150](docs/N150.ja.md) · [CI/CD](docs/CI_CD.ja.md) |
| モデル・データ・学習 | [モデル](models/README.ja.md) · [データ構成](data/README.ja.md) · [学習ガイド](training/README.ja.md) |
| 評価・ベンチマーク | [606人物評価](docs/MODEL_ACCURACY_20261103.ja.md) · [50人物比較](docs/CLASSIFIER_OPTIMIZATION.ja.md) · [N150 実機測定](docs/N150_BENCHMARK.ja.md) · [LFW/WIDER 性能](docs/STANDARD_DATASET_BENCHMARK.ja.md) · [LFW/WIDER 精度](docs/STANDARD_DATASET_ACCURACY.ja.md) |

---

## 📄 ライセンスと上流モデルの利用条件

- **プロジェクトコード**：[MIT ライセンス](LICENSE)。
- **事前学習済みモデル重み**：Git 対象外であり、上流ライセンスが適用されます。**AdaFace** は MIT ライセンス（`models/selected/ADAFACE_LICENSE`）、**InsightFace** 公開重み（`det_500m.onnx`、`w600k_r50.onnx`）は上流規約により**非商用研究用途限定**です。詳細は [モデル出典と条件](models/README.ja.md) を参照してください。
