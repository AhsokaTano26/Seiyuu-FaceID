# ネイティブ Python サービス配備バンドル（CI 成果物）

[English](python.md) | [简体中文](python.zh-CN.md) | [日本語](python.ja.md)

このコミットの Python ソース、`uv.lock`、設定ファイル、`systemd` テンプレートを含みます（モデルとキーは除外、検証元は `release/model-source.json`）。

**前提**：Linux、[uv](https://docs.astral.sh/uv/)、Python 3.13（API 実行）、Python 3.11+（初回モデル取得）。

## 1. OpenCV 実行時ライブラリの導入

Debian / Ubuntu の場合：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates libgl1 libglib2.0-0 libgomp1
```

*（他のディストリビューションでは同等の OpenGL / GLib / OpenMP ライブラリを導入してください。）*

## 2. 検証・モデル取得・起動

展開したディレクトリ内で実行します：

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
uv sync --locked --no-dev --extra api --python 3.13

export SEIYUU_FACEID_API_KEY='自身のランダムキーを設定'
SEIYUU_FACEID_CONFIG=configs/n150.yaml \
  uv run --no-sync uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 127.0.0.1 --port 8000 --workers 1
```

- **オフラインモデル取得**：`python3 tools/fetch_models.py --archive /path/to/downloaded-models.tar.gz` を使用（初回 `uv sync` にはネット接続が必要）。
- **既定機能**：HTTP API と `/docs` を提供。`configs/n150.yaml` は元のモデルとしきい値を維持し、C++ FTZ/DAZ は含みません。

## 3. systemd 本番設定

1. 本ディレクトリを `/opt/seiyuu-faceid` に配置し、`faceid` ユーザーにコード・`models/`・`.venv` の読み取り権限を付与します。
2. `deploy/faceid-native.env.example` を `/etc/seiyuu-faceid.env`（`root:root`、権限 `0600`）へコピーし、`SEIYUU_FACEID_API_KEY` を記入します。
3. `deploy/seiyuu-faceid.service` を `/etc/systemd/system/` に配置し、`daemon-reload` と `enable --now` を実行します（アップロード UI は既定オフ）。

詳細は [API ドキュメント](../../docs/API.ja.md) を参照してください。
