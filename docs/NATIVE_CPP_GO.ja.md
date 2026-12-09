# C++ 推論コア + Go HTTP ネイティブ配備ガイド

[English](NATIVE_CPP_GO.md) | [简体中文](NATIVE_CPP_GO.zh-CN.md) | [日本語](NATIVE_CPP_GO.ja.md)

Python レスの本番ランタイムです。単一の Go プロセスが `cgo` で C++17 推論ライブラリを直接呼び出し、既存の FP32 モデル（SCRFD・AdaFace IR101・InsightFace R50）と `0.95` しきい値をそのまま実行します。**Intel N150** などの省電力 Linux x86_64 向けに **FTZ/DAZ 高速パス**（`--flush-denormals`）も備えています。

> [!NOTE]
> - **構成物**：`bin/faceid-server` + 同階層の `lib/` 共有ライブラリ + モデルディレクトリ（完全静的単一バイナリではありません）。
> - **稼働時に Python や Docker は不要**です。Python は `native-model.json` の書き出しと整合性検証のみに使用します。
> - **API 範囲**：`/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch` を提供。`/docs`・`/redoc`・アップロード UI は含みません。

---

<a id="build"></a>

## 1. ソースからのビルドとモデル書き出し

対応ターゲット：**Linux `x86_64`**・**macOS `arm64`**（macOS 成果物は Linux では動作しません）。

**前提ツール**：C++17 コンパイラ、Make、CMake ≥ 3.20、Go ≥ 1.24、Python ≥ 3.10（SDK 展開用）、`curl`、`tar`、SHA-256 ツール。Debian/Ubuntu の例：

```bash
sudo apt-get install -y build-essential cmake curl ca-certificates python3
# さらに Go >= 1.24 を導入
```

### ネイティブランタイムのビルド

```bash
# フルビルド：ONNX Runtime 1.29.0 / OpenCV 5.0.0 / nlohmann/json 3.12.0 を取得・検証し、
# C++ コアと Go バイナリをコンパイル・テストして dist/native-runtime/ を生成
bash native/build.sh

# メモリが少ない環境（既定 4 並列）：
JOBS=2 bash native/build.sh

# アプリコードのみ変更した場合の高速再ビルド（OpenCV 省略）：
bash native/build.sh --app-only
```

> [!NOTE]
> ONNX Runtime 1.29.0 は Microsoft [公式 NuGet パッケージ](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.29.0) から固定 SHA-512 検証付きで取得します（Python 標準ライブラリで展開するため .NET / NuGet CLI 不要）。キャッシュは `dist/native-deps/downloads/` に保存されます。

### `native-model.json` の書き出し

元の ONNX／分類器ハッシュを検証し、`classifier.npz` を JSON へ可逆変換して `.sha256` サイドカーを生成します（既存ファイルは上書きしません）。

**標準互換プロファイル（全対応環境）：**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml
```

**FTZ/DAZ 高速プロファイル（Intel N150 / Linux x86_64 推奨）：**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml \
  --flush-denormals --output models/selected/native-n150.json
```

> [!IMPORTANT]
> `--flush-denormals` は各 C++ 推論呼び出しの前後で FTZ/DAZ を有効化・復元します（Go スレッドスケジューリング対応）。FP32 重みと `0.95` しきい値は変わらず、Linux `x86_64` 専用（macOS ARM は拒否）、1,051 切り出しで全判定一致（Top-1 `98.48%`）を確認済みです。YAML 変更後は再書き出しが必要です。

ディレクトリ構成を保持してください：

```text
models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz           # 起動時ハッシュ検証用（実行時に Python は不使用）
    ├── native-model.json
    └── native-model.json.sha256
```

---

<a id="startup-and-api"></a>

## 2. ローカル起動とベンチマーク

```bash
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
dist/native-runtime/bin/faceid-server \
  -model models/selected/native-model.json \
  -addr 127.0.0.1:8000
```

`curl` または同梱の `faceid-bench`（Python 不要）で確認します：

```bash
curl --fail http://127.0.0.1:8000/ready
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" -F 'file=@photo.jpg'

# 平均 / P50 / P95 HTTP レイテンシとサーバー処理時間を計測
dist/native-runtime/bin/faceid-bench -url http://127.0.0.1:8000 \
  -image ./photo.jpg -warmups 3 -runs 20
```

### 制限と動作仕様

- **アップロード制限**：1 ファイル 10 MiB、1 リクエスト 81 MiB、2,000 万画素、バッチ最大 8 枚。静止 JPEG/PNG/WebP（EXIF 反映）対応、APNG は全面拒否。32 KiB 超のパートは一時ディレクトリに退避し終了時削除。
- **同時実行・キュー**：推論はプロセス内で直列実行し、解析・待機・実行中を含め最大 8 リクエストを収容。超過は `503 server_busy`、待機中キャンセルは `408 request_cancelled`。
- **グレースフル停止**：HTTP 停止待機 90 秒。進行中のネイティブ推論完了後にモデルを解放。
- **API 契約**：認識フィールドは [API.ja.md](API.ja.md) に準拠（エラー文言のみ若干異なる場合あり）。

---

<a id="linux-systemd-部署"></a>
<a id="linux-systemd"></a>

## 3. Linux systemd 本番配備

[`native/deploy/seiyuu-faceid.service`](../native/deploy/seiyuu-faceid.service) は `DynamicUser`、読み取り専用ファイルシステム、専用 `/tmp` を使用し、既定で `0.0.0.0:8000` を待ち受けます。

### 1. リリース構成とキーファイルの配置

```text
/opt/seiyuu-faceid/
├── current -> releases/<version>
└── releases/<version>/
    ├── runtime/
    │   ├── bin/faceid-server
    │   ├── lib/...
    │   └── licenses/...
    └── models/
        ├── det_500m.onnx
        └── selected/
            ├── adaface_ir101.onnx
            ├── w600k_r50.onnx
            ├── classifier.npz
            ├── native-model.json          # native-n150.json からリネームした場合
            └── native-model.json.sha256   # リネーム後のファイル名で再生成
```

`root:root`・権限 `0600` で `/etc/seiyuu-faceid/api.env` を作成し `SEIYUU_FACEID_API_KEY=<キー>` を記入します。ポート `8000` の空きを確認してください。

### 2. 有効化と確認

```bash
sudo install -m 0644 native/deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

curl --fail http://127.0.0.1:8000/ready
sudo systemctl status seiyuu-faceid.service
```

### Docker へのロールバック

ポート競合を防ぐため、必ず systemd サービスを停止してから旧コンテナを起動します。

```bash
sudo systemctl disable --now seiyuu-faceid.service
docker update --restart=unless-stopped <元のコンテナ名>
docker start <元のコンテナ名>
curl --fail http://127.0.0.1:8000/ready
```

---

<a id="parity-validation"></a>

## 4. 整合性検証とベンチマーク要約

```bash
# Linux は .so、macOS は .dylib を指定
uv run --extra api python tools/validate_native.py \
  --library dist/native-runtime/lib/libfaceid_core.so \
  --model models/selected/native-model.json --config configs/n150.yaml \
  --crop-dir /path/to/aligned-112-crops \
  --image-dir /path/to/original-images --encoded --output /tmp/native-parity.json
```

<a id="local-regression"></a>
<a id="local-http-resources"></a>
<a id="standard-dataset-retest"></a>

### 主な実測結果

| 環境・テスト | 要約 |
| --- | --- |
| **macOS ARM64 整合性（1,051 切り出し + 12 原画像）** | Top-1・Top-5・`0.95` 判定すべて一致（**98.48%**、1,035/1,051）。最大特徴差 `2.24e-8`、最大確率差 `3.58e-7`。 |
| **macOS ARM64 HTTP（12 原画像 × 4 周、3 プロセス）** | C++/Go 対 Python：平均 **85.00 ms vs 94.13 ms（-9.7%）**、P95 **103.15 ms vs 113.83 ms（-9.4%）**、ピーク RSS **1026.94 MiB vs 1160.89 MiB（-11.5%）**。 |
| **M4 Pro LFW / WIDER FACE（756 枚、9,072 件）** | 完全識別平均 **58.82 / 75.33 ms（-1.83% / -2.67%）**、検出のみ **-7.9% / -14.7%**、中央ピーク RSS **-3.8%**。精度：LFW **99.13%**（6,000 ペア）、WIDER Easy/Med/Hard AP **85.49 / 79.48 / 48.84**（×100）。[性能](STANDARD_DATASET_BENCHMARK.ja.md)・[精度](STANDARD_DATASET_ACCURACY.ja.md)。 |
| **Intel N150 + 8 GB（Linux x86_64）** | 標準ベースラインでは有意な高速化なし。**FTZ/DAZ（`--flush-denormals`）** は平均 **約 0.681 秒/件**・Top-1 **98.48%** 維持で 2026-10-28 に本番切替済み（長期・負荷試験は未完）。[N150 報告](N150_BENCHMARK.ja.md)。 |

設計の詳細は [技術アーキテクチャ](TECHNICAL_ARCHITECTURE.ja.md) と [ネイティブ設計](../native/DESIGN.ja.md) を参照してください。
