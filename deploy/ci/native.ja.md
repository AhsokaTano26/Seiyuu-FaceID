# ネイティブ C++ / Go 配備バンドル（Linux amd64 CI 成果物）

[English](native.md) | [简体中文](native.zh-CN.md) | [日本語](native.ja.md)

ビルド済みの **Linux `x86_64`** ランタイム（`bin/faceid-server`、`lib/` 共有ライブラリ、ライセンス、書き出し済みモデル JSON）です。対象ホストでの**コンパイル・Docker・常駐 Python は不要**です。

**互換性**：Ubuntu 22.04（`glibc 2.35+`）ベース。標準の `libstdc++`・`libgcc`・`libm`・`libpthread` が必要で、他アーキテクチャでは動作しません。Python 3.11+ は初回の `fetch_models.py` 実行時のみ必要です（別環境で取得した `models/` のコピーも可）。

## 1. 検証・モデル取得・起動確認

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
export SEIYUU_FACEID_API_KEY='自身のランダムキーを設定'
runtime/bin/faceid-server -model models/selected/native-model.json -addr 127.0.0.1:8000
```

- **オフラインモデル取得**：`python3 tools/fetch_models.py --archive /path/to/models.tar.gz`。
- **FTZ/DAZ と互換モード**：`native-model.json` は N150 検証済みの FTZ/DAZ 高速パスを既定で有効化します（FP32 重み・しきい値は維持）。標準浮動小数点モードを使う場合は `-model models/selected/native-compatible.json`（対応する `.sha256` を保持）を指定してください。相対パス構成を維持してください。

## 2. systemd 本番配備

1. 展開内容を `/opt/seiyuu-faceid/releases/<version>` に配置し、`/opt/seiyuu-faceid/current` のシンボリックリンクを向けます。
2. `/etc/seiyuu-faceid/api.env`（`root:root`、権限 `0600`）を作成し、`SEIYUU_FACEID_API_KEY=<キー>` を記入します。
3. ポート `8000` の空きを確認（テンプレートは `0.0.0.0:8000` で待ち受け）した上で起動します：

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
```

本ランタイムは HTTP API のみ提供します（アップロード UI や `/docs` なし）。仕様は [API ドキュメント](../../docs/API.ja.md) を参照してください。
