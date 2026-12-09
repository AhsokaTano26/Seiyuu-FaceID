# Docker Compose 配備バンドル（CI 成果物）

[English](docker.md) | [简体中文](docker.zh-CN.md) | [日本語](docker.ja.md)

**前提**：Docker Engine + Docker Compose v2（`linux/amd64` / `linux/arm64`）、および初回モデル取得用の Python 3.11+。

- `.env.example` はこのコミットの Docker Hub イメージタグを固定しています（Python API + `/docs`、アップロード UI は既定オフ）。
- 高速なネイティブ C++/Go 版は `native-linux-amd64` 成果物を使用してください。

## 1. 検証・モデル取得・`.env` 設定

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
cp .env.example .env
chmod 600 .env
```

*（オフライン：`python3 tools/fetch_models.py --archive /path/to/models.tar.gz` または事前取得済み `models/` をコピー。）*

`openssl rand -hex 32` で生成したキーを `.env` の `SEIYUU_FACEID_API_KEY=` に記入します。

## 2. 取得・起動

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 期待値：{"status":"ready"}
```

- **Intel N150 省 CPU スレッドプリセット**（Python 版、ネイティブ FTZ/DAZ なし）：
  ```bash
  docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
  ```
- **完全オフライン**：対応アーキテクチャのイメージを `docker save` / `docker load` し、`docker compose up -d --pull never --wait --wait-timeout 180` で起動します。

詳細は [API ドキュメント](../../docs/API.ja.md) を参照してください。
