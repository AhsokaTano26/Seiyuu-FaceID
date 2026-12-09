# 独立 Linux 配備バンドル運用ガイド

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

このディレクトリには検証済みモデル・設定・Docker Compose ファイル一式が含まれています。起動後、検出・整列・人物識別は**対象サーバーの CPU 上で完全ローカル動作**し、ホスト側 Python・PyPI・開発機・外部 API は不要です。

**前提**：対象サーバーに Docker Engine と Docker Compose v2 が導入済みであり、`tano26/seiyuu-faceid` のアーキテクチャ（`linux/amd64` / `linux/arm64`）と一致すること。

---

<a id="启动"></a>

## 1. クイックスタート

展開したこのディレクトリ内で実行してください。

### ファイル検証と `.env` 設定

```bash
sha256sum --check SHA256SUMS
cp .env.example .env
chmod 600 .env
```

`openssl rand -hex 32` でランダムキーを生成し、`.env` の `SEIYUU_FACEID_API_KEY=` に記入します。既定では `0.0.0.0:8000` で待ち受けます（必要に応じて `FACEID_BIND_ADDRESS`・`FACEID_PORT` を変更）。

### サービス起動

**標準手順（Docker Hub からイメージを取得）：**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 期待値：{"status":"ready"}
```

**完全オフライン手順（`image.tar` 同梱時）：**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
```

**Intel N150 + 8 GB 省 CPU プリセット（任意）：**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!NOTE]
> - `compose.yaml` は `pull_policy: never` のため、再起動や再作成はオフラインで動作します。導入・更新時のみ `docker compose pull --policy always` を使用してください。
> - ホストとコンテナの双方から `models/` および `configs/default.yaml` を読み取れる必要があります。
> - 初回ロードが 180 秒を超える場合は、`docker compose logs faceid` を確認してからタイムアウトを延長してください。

---

<a id="远程调用"></a>

## 2. クライアントからの呼び出し確認

サーバーの `.env` と同じキーを設定して呼び出します。

```bash
export FACEID_URL='http://<サーバーIP>:8000'
export FACEID_API_KEY='<設定したキー>'

curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

対象ポートを許可し、公開環境では **HTTPS リバースプロキシ** を経由してください。全仕様は [API.ja.md](../docs/API.ja.md)、オンライン文書は `/docs` にあります（アップロードテストページは既定オフ）。

---

<a id="运维"></a>

## 3. 運用と移行

| 操作 | コマンド |
| --- | --- |
| 状態確認 | `docker compose ps` |
| ログ確認 | `docker compose logs --tail 100 faceid` |
| CPU・メモリ確認 | `docker stats --no-stream` |
| 設定・モデル更新の反映 | `docker compose restart faceid` |
| `.env` 変更の反映 | `docker compose up -d --force-recreate` |
| イメージ更新 | `.env` の版を控えてから `docker compose pull --policy always && docker compose up -d` |
| 停止 | `docker compose down` |

- **リソース目安**：CPU 専用・1 ワーカー。2 コア / 4 GiB メモリを出発点に対象機で実測してください（重みファイル約 417 MiB、実行時メモリは別途必要）。
- **Intel N150 プリセット**：FP32 重みと並列バックボーンを維持しつつ各 1 スレッド・スピン無効化します。詳細は [N150 ガイド](../docs/N150.ja.md)。
- **復旧**：`unless-stopped` によりクラッシュやホスト再起動から復旧します（`unhealthy` のみでは再起動しません）。
- **バックアップと規約**：ディレクトリ全体で移行可能です。モデルの出典と利用条件は `models/selected/MODEL_CARD.md` と `manifest.json` を確認してください。
