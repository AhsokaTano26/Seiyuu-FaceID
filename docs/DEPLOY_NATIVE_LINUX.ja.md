# ネイティブ Linux 配備ガイド（Python + systemd、Docker なし）

[English](DEPLOY_NATIVE_LINUX.md) | [简体中文](DEPLOY_NATIVE_LINUX.zh-CN.md) | [日本語](DEPLOY_NATIVE_LINUX.ja.md)

Docker を使用せず、**Debian / Ubuntu（`amd64`）** 上で Python FastAPI サービスを `systemd` 管理する手順です。主なモデル計算は ONNX Runtime のネイティブ C++ エンジンで実行されます。

> [!TIP]
> - コンテナ分離やオフライン `.tar.gz` バンドルが必要な場合：[Docker・オフライン配備](DEPLOY_LINUX.ja.md)
> - Python レス実行や Intel N150 FTZ/DAZ 高速化：[C++ / Go ネイティブ配備](NATIVE_CPP_GO.ja.md)
> - Intel N150 + 8 GB 機：`configs/n150.yaml` から開始してください（[Intel N150 ガイド](N150.ja.md)）。

---

<a id="安装代码运行时和模型"></a>

## ステップ 1：依存パッケージ・コード・モデルの配置

あらかじめ [uv 公式手順](https://docs.astral.sh/uv/getting-started/installation/) に従い `/usr/local/bin/uv` を用意します（システム Python 3.13 の別途導入は不要です）。

### 1. OS ライブラリ・ユーザー・リポジトリの準備

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates openssl libgl1 libglib2.0-0 libgomp1

sudo useradd --system --user-group --home-dir /opt/seiyuu-faceid \
  --no-create-home --shell /usr/sbin/nologin faceid

sudo git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git /opt/seiyuu-faceid
cd /opt/seiyuu-faceid
```

*（`faceid` ユーザーや `/opt/seiyuu-faceid` が既存の場合は再利用してください。）*

### 2. モデル重みの取得・配置

固定版リリースを直接取得・検証できます（Python 3.11+ が必要）：

```bash
sudo python3 tools/fetch_models.py
```

または承認済みモデルを手動配置します（`MODEL_CARD.md` と `ADAFACE_LICENSE` を保持し、学習写真やローカル鍵はコピーしないでください。一覧は [Linux 配備ガイド](DEPLOY_LINUX.ja.md#2-生成模型和部署配置包)）。

```text
/opt/seiyuu-faceid/models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz
    ├── manifest.json
    ├── MODEL_CARD.md
    └── ADAFACE_LICENSE
```

### 3. 固定 API 依存関係のインストール

```bash
sudo env UV_PYTHON_INSTALL_DIR=/opt/seiyuu-faceid/.python \
  UV_CACHE_DIR=/opt/seiyuu-faceid/.uv-cache \
  UV_LINK_MODE=copy \
  UV_MANAGED_PYTHON=1 \
  UV_PYTHON_DOWNLOADS=automatic \
  /usr/local/bin/uv sync --locked --no-dev --extra api --python 3.13

sudo chown -R faceid:faceid /opt/seiyuu-faceid

# サービスユーザーでインポート確認
sudo -u faceid /opt/seiyuu-faceid/.venv/bin/python -c \
  'import cv2, numpy, onnxruntime; from seiyuu_faceid.api.app import create_app'
```

> [!NOTE]
> `.python` と `UV_LINK_MODE=copy` により `.venv` が root 専用キャッシュへ依存するのを防ぎます。稼働時は `.venv` を直接起動し、`uv` や外部ダウンロードは実行しません（[uv 環境変数リファレンス](https://docs.astral.sh/uv/reference/environment/)）。

---

<a id="启动服务"></a>

## ステップ 2：systemd サービスの設定と起動

### 1. 環境変数ファイルの作成

```bash
sudo install -m 0600 deploy/faceid-native.env.example /etc/seiyuu-faceid.env
sudoedit /etc/seiyuu-faceid.env
```

`openssl rand -hex 32` で生成したランダムキーを `SEIYUU_FACEID_API_KEY=` に設定してください。

> [!WARNING]
> 空文字のままにすると API 認証が無効になります。`/etc/seiyuu-faceid.env` は `root:root`・`0600` のまま保持し、リポジトリへコミットしないでください。

### 2. ユニットのインストールと有効化

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/seiyuu-faceid.service
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

# 状態と準備確認
sudo systemctl status seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
# 期待値：{"status":"ready"}
```

既定では **`127.0.0.1:8000`** で 1 ワーカー起動します（グレースフルシャットダウン 60 秒、systemd 停止タイムアウト 90 秒）。外部公開は HTTPS リバースプロキシ経由とし、Bearer 認証を維持してください（[API ドキュメント](API.ja.md)）。

### 日常運用コマンド

| 操作 | コマンド |
| --- | --- |
| ログ追跡 | `sudo journalctl -u seiyuu-faceid.service -f` |
| 設定・環境変数変更の反映 | `sudo systemctl restart seiyuu-faceid.service` |
| コード・依存関係の更新 | サービス停止 → `git pull` → `uv sync` + `chown` 再実行 → サービス起動 |

---

<a id="在同一主机比较资源"></a>

## ステップ 3：同一ホストでのリソース比較（任意）

CPU・メモリ競合を避けるため、計測前に API サービスを停止します。

```bash
sudo systemctl stop seiyuu-faceid.service
cd /opt/seiyuu-faceid

sudo -u faceid env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python tools/benchmark_target.py --config configs/n150.yaml \
  --synthetic --samples 8 --runs 5 --warmups 2 --repeats 2 \
  --output /tmp/n150-native-benchmark.json > /tmp/n150-native-stdout.json

sudo systemctl start seiyuu-faceid.service
```

> [!NOTE]
> - 既存の出力ファイルは上書きされないため、再実行ごとに新しい `/tmp/*.json` 名を指定してください。
> - 合成切り出し計測は整列済み顔の特徴抽出・分類のみを測ります（検出・HTTP 時間は含みません）。
> - Docker 版と比較する際は同一ホスト・同一条件で直列実行し、コンテナ総メモリとプロセス RSS の単純差分や macOS 計測値からの推測は避けてください。
