# Linux 配備ガイド（Docker・オフライン配備）

[English](DEPLOY_LINUX.md) | [简体中文](DEPLOY_LINUX.zh-CN.md) | [日本語](DEPLOY_LINUX.ja.md)

Docker Compose を用いて Linux サーバー（`amd64` / `arm64`）へ **Seiyuu FaceID** を配備する手順です。検出・整列・人物識別はすべてサーバーの CPU 上で**完全ローカル実行**され、GPU・実行時 PyPI・開発機への接続・外部 API は不要です。

> [!TIP]
> **別の構成をお探しですか？**
> - Docker を使わない場合：[Python + systemd 配備ガイド](DEPLOY_NATIVE_LINUX.ja.md)
> - Python レス運用や Intel N150 高速パス（`--flush-denormals`）：[C++ / Go ネイティブ配備](NATIVE_CPP_GO.ja.md)
> - Intel N150 + 8 GB の省 CPU 調整：[Intel N150 ガイド](N150.ja.md)

---

## 前提条件とサイジング目安

| 項目 | 推奨 |
| --- | --- |
| **OS・アーキテクチャ** | Linux `x86_64`（`linux/amd64`）または `aarch64`（`linux/arm64`）— `uname -m` で確認 |
| **必要ソフト** | Docker Engine + Docker Compose v2 |
| **検証開始目安** | 2 コア CPU、4 GiB メモリ（計画の出発点。最小構成は対象機で実測） |
| **ディスク** | モデル重み約 417 MiB + コンテナイメージ容量 |
| **アクセラレータ** | CPU 専用（サーバー GPU は自動利用されません） |

> [!NOTE]
> 既定設定は 1 ワーカー、2 バックボーン並列×各 2 スレッド（最大約 4 計算スレッド）です。2 コア機や CPU 制限環境では `runtime.parallel_backbones: false` または `runtime.intra_op_threads: 1`（あるいは `configs/n150.yaml`）を試して実測してください。

---

## 配備パスの選択

| パス | 適した環境 | 必要なもの |
| --- | --- | --- |
| **パス A：オンラインサーバー（最速）** | Docker Hub へ接続可能 | モデル＋設定バンドル |
| **パス B：完全オフラインサーバー** | 外部ネット／Docker Hub 不可 | `image.tar` 同梱のオフライン `.tar.gz` |

---

<a id="1-通过-github-actions-发布到-docker-hub"></a>

## ステップ 1：Docker Hub イメージ（CI 自動公開）

マルチアーキテクチャイメージ（`linux/amd64` / `linux/arm64`）は `.github/workflows/ci.yml` により [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid) へ公開されます。

独自フォークで公開する場合：

1. GitHub [Actions Secrets](https://github.com/AhsokaTano26/Seiyuu-FaceID/settings/secrets/actions) に `DOCKERHUB_TOKEN` を登録（ログイン名は `tano26` 固定）。
2. `main` へプッシュ（または Actions で `CI and Docker Hub` を手動実行）。PR は検査・テストのみで公開しません。

| トリガー | 公開タグ |
| --- | --- |
| `main` へのプッシュ／手動実行 | `latest`、`sha-<完全コミットSHA>` |
| バージョンタグ（例：`v0.1.0`） | `0.1.0`、`sha-<完全コミットSHA>`（`latest` は上書きしません） |

> [!NOTE]
> イメージには `uv.lock` に基づく API 依存のみを含め（Streamlit・学習・テスト除外）、モデル重み・`.env`・個人データは含めません。モデルは実行時に読み取り専用でマウントします。

---

<a id="2-生成模型和部署配置包"></a>

## ステップ 2：配備バンドルの作成

モデルは Git 管理外のため、完全なモデルを保持するマシンでバンドルを作成します。

```text
models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz
    ├── manifest.json
    ├── MODEL_CARD.md
    └── ADAFACE_LICENSE
```

### パス A：標準バンドル（対象機から Docker Hub を取得）

Python 標準ライブラリのみで動作し、4 つのモデルの SHA-256 を検証して `SHA256SUMS` を生成します。

```bash
python3 tools/package_deployment.py \
  --output dist/seiyuu-faceid-deployment

tar -C dist -czf dist/seiyuu-faceid-deployment.tar.gz seiyuu-faceid-deployment
```

### パス B：完全オフラインバンドル（`image.tar` 同梱）

ネット接続可能なマシンで、対象機と一致するアーキテクチャのイメージを書き出します（`x86_64` → `linux/amd64`、`aarch64` → `linux/arm64`）。

```bash
docker pull --platform linux/amd64 tano26/seiyuu-faceid:latest
mkdir -p dist
docker image save --output dist/image-linux-amd64.tar tano26/seiyuu-faceid:latest

python3 tools/package_deployment.py \
  --image-tar dist/image-linux-amd64.tar \
  --output dist/seiyuu-faceid-offline

tar -C dist -czf dist/seiyuu-faceid-offline.tar.gz seiyuu-faceid-offline
```

生成した `.tar.gz` を対象 Linux サーバーへ転送してください。

---

<a id="3-在目标-linux-服务器启动"></a>

## ステップ 3：Linux サーバーでの起動

### 1. 展開・検証・`.env` 設定

```bash
tar -xzf seiyuu-faceid-deployment.tar.gz
cd seiyuu-faceid-deployment

# 全ファイルの整合性を検証
sha256sum --check SHA256SUMS

# .env を作成し権限を制限
cp .env.example .env
chmod 600 .env
```

ランダムな API キーを生成し、`.env` の `SEIYUU_FACEID_API_KEY=` に設定します。

```bash
openssl rand -hex 32
```

主な `.env` 項目：

| 変数 | 既定値 | 用途 |
| --- | --- | --- |
| `SEIYUU_FACEID_API_KEY` | *（必須）* | `/v1/*`・`/api/v1/detect` 用の Bearer キー |
| `FACEID_IMAGE` | `tano26/seiyuu-faceid:latest` | 本番環境ではバージョンタグや `sha-<SHA>` 固定を推奨 |
| `FACEID_BIND_ADDRESS` | `0.0.0.0` | HTTPS リバースプロキシ配下では `127.0.0.1` 推奨 |
| `FACEID_PORT` | `8000` | ホスト側公開ポート |

### 2. 起動と準備確認

**オンラインサーバー（パス A）：**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 期待値：{"status":"ready"}
```

**オフラインサーバー（パス B、`image.tar` 同梱）：**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 期待値：{"status":"ready"}
```

**Intel N150 + 8 GB 省 CPU プリセット（任意）：**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!IMPORTANT]
> - `compose.yaml` は `pull_policy: never` を指定しているため、以降の再起動・再作成はオフラインで動作します。更新時のみ `docker compose pull --policy always` を実行してください。
> - コンテナ UID `10001` が `models/` と `configs/default.yaml` を読み取れる必要があります。手動配置する場合はファイル `0644`・ディレクトリ `0755` を維持してください。

### 3. リモートクライアントからの疎通確認

```bash
export FACEID_URL='http://<サーバーIP>:8000'
export FACEID_API_KEY='<設定したキー>'

curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

ファイアウォールやセキュリティグループで対象ポートを許可し、公開ネットワークでは必ず **HTTPS リバースプロキシ** を経由してください。詳細は [API ドキュメント](API.ja.md) を参照してください。

---

<a id="4-检查和维护"></a>

## ステップ 4：運用・メンテナンス

### よく使うコマンド一覧

| 操作 | コマンド |
| --- | --- |
| コンテナ状態確認 | `docker compose ps` |
| 直近ログ確認 | `docker compose logs --tail 100 faceid` |
| CPU・メモリ監視 | `docker stats --no-stream` |
| `configs/*.yaml` やモデル更新の反映 | `docker compose restart faceid` |
| `.env` 変更の反映 | `docker compose up -d --force-recreate` |
| イメージ更新 | `docker compose pull --policy always && docker compose up -d` |
| 停止・削除 | `docker compose down` |

### 受け入れチェックリスト

- [ ] `GET /ready` が `{"status":"ready"}` を返す
- [ ] 認証付き `GET /v1/model` が期待する `model_id` と `class_count` を返す
- [ ] 既知人物のテスト画像で `POST /v1/recognize` が正常識別される
- [ ] キーなしの `POST /v1/recognize` が HTTP `401` を返す
- [ ] `docker compose restart faceid` 後に正常復帰する
- [ ] `docker stats --no-stream` と実リクエストでメモリ・レイテンシを記録

> [!NOTE]
> - `restart: unless-stopped` はプロセス終了やホスト再起動から復旧しますが、`unhealthy` のみでは自動再起動しません。
> - 配備ディレクトリ全体（`.env` と `models/` を含む）をバックアップすれば別サーバーへそのまま移行できます。
> - モデルファイルは約 417 MiB ですが実行時メモリとは異なり、ワーカーを増やすとモデルメモリも増加します。

### 参考リンク

- [uv Docker 統合](https://docs.astral.sh/uv/guides/integration/docker/) · [Actions イメージ公開](https://docs.docker.com/build/ci/github-actions/push-multi-registries/) · [Compose 環境変数](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/) · [Compose サービス仕様](https://docs.docker.com/reference/compose-file/services/)
