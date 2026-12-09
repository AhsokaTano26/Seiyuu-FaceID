# Seiyuu FaceID HTTP API リファレンス

[English](API.md) | [简体中文](API.zh-CN.md) | [日本語](API.ja.md)

ローカル実行型 **Seiyuu FaceID** HTTP サービスのインターフェース仕様です（Python FastAPI 版・ネイティブ C++/Go 版の両方に対応）。検出・識別はすべてローカル CPU の SCRFD + AdaFace IR101 + InsightFace R50 で完結します。

---

<a id="安装与启动"></a>

## 1. クイックスタートと環境変数

リポジトリルートで実行します（`models/det_500m.onnx` と `models/selected/` が未取得の場合は `python3 tools/fetch_models.py` を先に実行）。

```bash
uv sync --locked --extra api --extra web --extra dev
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

起動時にモデルを一度読み込み SHA-256 検証を行います。欠損や検証失敗時は即座に終了します。

### 同梱ルート（Python 版）

- **ベース URL**：`http://127.0.0.1:8000`
- **簡易テストページ**：`/`（`SEIYUU_FACEID_SERVE_UI=0` で無効化）
- **インタラクティブ文書**：`/docs`（Swagger UI）、`/redoc`（ReDoc）、`/openapi.json`

### 環境変数

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `SEIYUU_FACEID_CONFIG` | `configs/default.yaml` | YAML 設定パス（相対パスは起動ディレクトリ基準） |
| `SEIYUU_FACEID_API_KEY` | *（未設定）* | 任意 Bearer キー。設定時は全 `/v1/*` と `/api/v1/detect` で `Authorization: Bearer <キー>` が必須（ヘルスチェック・文書は不要） |
| `SEIYUU_FACEID_SERVE_UI` | `1` | `0` で `/` テストページを無効化し API と文書のみ提供 |

UI を無効化して LAN 公開する例：

```bash
SEIYUU_FACEID_SERVE_UI=0 uv run --extra api uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 0.0.0.0 --port 8000
```

*（クライアントからは `0.0.0.0` ではなく到達可能なサーバー IP を指定してください。）*

---

<a id="接口一览"></a>

## 2. エンドポイント一覧

| メソッド | パス | 認証 | 用途 |
| --- | --- | :---: | --- |
| `GET` | `/health` | 不要 | プロセス稼働確認 |
| `GET` | `/ready` | 不要 | モデル準備状態確認 |
| `GET` | `/v1/model` | 必要 | モデル ID、人物一覧、既定値、アップロード制限 |
| `POST` | `/api/v1/detect` | 必要 + ローカル/CIDR | 同一ホスト向け高速顔有無検出（`has_face`、`face_count`、`faces`） |
| `POST` | `/v1/detect` | 必要 | 検出矩形、スコア、5 点ランドマークのみ |
| `POST` | `/v1/recognize` | 必要 | 単一画像の顔検出・人物識別 |
| `POST` | `/v1/recognize/batch` | 必要 | 送信順の一括識別（最大 8 枚） |

---

<a id="图片与参数约定"></a>

## 3. 画像・パラメータ規約

| 項目 | 仕様 |
| --- | --- |
| **送信形式** | `multipart/form-data`（単体は `file`、バッチは `files` を繰り返し指定）。ローカルパス・URL・Base64 JSON は非対応 |
| **対応形式** | 静止 **JPEG / PNG / WebP**（実バイトで判定、アニメーション/APNG は拒否）。EXIF 回転を自動適用し、グレースケール・透過画像は 3 チャンネルへ変換 |
| **上限** | 1 ファイル **10 MiB**（`10,485,760` バイト）・**2,000 万画素**（デコード前検査）・バッチ最大 **8 枚**・リクエスト全体 **81 MiB** |
| **座標系** | EXIF 補正後の左上原点・ピクセル単位。`bbox` は `[x1, y1, x2, y2]`、5 点は左目・右目・鼻先・左口角・右口角 |
| **クエリ上書き** | 識別系は `top_k`（`1–50`、既定 `5`）と `probability_threshold`（`0–1`、既定 `0.95`）をリクエスト単位で指定可能 |
| **プライバシー・計測** | アップロード画像はデータセットへ保存されません。`processing_ms` はデコード＋推論時間のみ（送信・待機除外） |

---

<a id="健康检查"></a>

## 4. ヘルスチェック

```bash
curl --fail http://127.0.0.1:8000/health   # -> {"status": "ok"}
curl --fail http://127.0.0.1:8000/ready    # -> {"status": "ready"}
```

モデル未準備時は `/ready` が HTTP `503`（`model_unavailable`）を返します。推論実行中もブロックされません。

---

<a id="同机服务的人脸检测"></a>

## 5. 同一ホスト向け顔有無検出（`POST /api/v1/detect`）

Python・C++/Go 両版対応。起動時に読み込んだ SCRFD を再利用します。任意の `score_threshold`（`0 < value ≤ 1`、既定は `detector.score_threshold` の `0.50`）を指定可能です。

```bash
curl --fail-with-body 'http://127.0.0.1:8000/api/v1/detect?score_threshold=0.7' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

```json
{
  "has_face": true,
  "face_count": 1,
  "faces": [{"bbox": [38.2, 27.1, 104.5, 119.7], "detector_score": 0.93}]
}
```

該当顔なしの場合は HTTP `200` で `{"has_face":false,"face_count":0,"faces":[]}` を返します。

| 設定 | 既定値 | 効果 |
| --- | ---: | --- |
| `SEIYUU_FACEID_DETECT_MAX_PIXELS` | `20000000` | 最大画素数（デコード前検査、1 ファイル上限 10 MiB） |
| `detector.max_long_edge` | `1920` | 長辺超過時に等比縮小して検出 |
| `SEIYUU_FACEID_DETECT_TIMEOUT_MS` | `5000` | 受信後の総ミリ秒予算（超過時は HTTP `503` `detection_timeout`） |
| `SEIYUU_FACEID_DETECT_CLIENT_CIDR` | *（空）* | 既定はループバックのみ許可。同一ホストコンテナ向けに 1 つのプライベート CIDR（例：`172.29.0.3/32`）を追加許可可能 |

> [!WARNING]
> ローカルのリバースプロキシは `127.0.0.1` から接続するため、公開プロキシから `/api/v1/detect` を必ず除外してください。

---

<a id="模型信息"></a>

## 6. モデル情報（`GET /v1/model`）

```bash
curl --fail http://127.0.0.1:8000/v1/model \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY"
```

`model_id`、`recognition_id`、`class_count`、`class_names`、`defaults`、`limits`、`supported_formats`（`["JPEG", "PNG", "WEBP"]`）を返します。

---

<a id="单图识别"></a>

## 7. 単一画像識別（`POST /v1/recognize`）

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

curl --fail-with-body \
  'http://127.0.0.1:8000/v1/recognize?top_k=3&probability_threshold=0.98' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

レスポンス例（値は例示）：

```json
{
  "model_id": "model-sha256",
  "image": {"filename": "photo.jpg", "width": 1000, "height": 1200},
  "face_count": 1,
  "processing_ms": 120.5,
  "faces": [
    {
      "bbox": [100.0, 120.0, 300.0, 340.0],
      "detector_score": 0.89,
      "quality_score": 1.0,
      "quality_reasons": [],
      "status": "recognized",
      "identity": "上坂堇",
      "probability_threshold": 0.95,
      "decision_reason": null,
      "score_type": "class_probability",
      "candidates": [{"identity": "上坂堇", "score": 0.9999}]
    }
  ]
}
```

| 状態・フィールド | 意味 |
| --- | --- |
| `recognized` | 品質検査通過かつ最高確率がしきい値以上（`identity` に結果） |
| `review` + `low_probability` | 最高確率が不足（`identity: null`、`candidates` を保持） |
| `review` + `quality_rejected` | 顔が小さすぎる／不鮮明（`identity: null`、候補なし） |
| `quality_reasons` | `face_too_small` または `too_blurry` |
| `score_type` | `class_probability`（学習済み人物集合内の閉集合確率） |

> [!IMPORTANT]
> 閉集合確率は任意の人物が既知集合に属することを保証しません。未知人物・キャラクター画像の棄却は未校正です。

---

<a id="仅检测"></a>

## 8. 検出のみ（`POST /v1/detect`）

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/detect \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

各顔は `bbox`、`detector_score`、`landmarks`（5 点）を返し、分類や品質棄却は行いません。

---

<a id="批量识别"></a>

## 9. バッチ識別（`POST /v1/recognize/batch`）

```bash
curl --fail-with-body 'http://127.0.0.1:8000/v1/recognize/batch?top_k=3' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'files=@photo1.jpg' -F 'files=@photo2.png'
```

送信順の `{"results": [...]}`（0 始まりの `index` 付き）を返します。個別画像の破損や形式違反はその要素のみ `error` となり、他の画像は継続処理されます。バッチ数超過・パラメータ不正・認証失敗は推論前に全体拒否されます。

---

<a id="错误格式"></a>

## 10. エラー形式とコード一覧

全エラーは `{"error": {"code": "...", "message": "..."}}`（バリデーションエラーは `details` 付き）で返り、画像内容・キー・ローカルパスは含めません。

| HTTP | code | 条件 |
| ---: | --- | --- |
| 400 | `empty_file` | 空ファイル |
| 400 | `invalid_image` | 破損またはデコード不可 |
| 400 | `bad_request` | 不正な multipart / ヘッダー |
| 401 | `unauthorized` | 無効または欠落した Bearer キー |
| 403 | `internal_only` | `/api/v1/detect` で未許可の接続元 |
| 404 | `not_found` | 存在しないルート |
| 405 | `method_not_allowed` | 不正な HTTP メソッド |
| 413 | `file_too_large` | 1 ファイル 10 MiB 超過 |
| 413 | `request_too_large` | リクエスト全体 81 MiB 超過 |
| 413 | `image_too_large` | 画素数上限超過 |
| 415 | `unsupported_image` | アニメーションまたは非 JPEG/PNG/WebP |
| 422 | `validation_error` | 必須項目欠落・範囲外・バッチ数 1–8 外 |
| 500 | `internal_error` | 推論または内部エラー（詳細はログのみ） |
| 503 | `model_unavailable` | モデル未準備 |
| 503 | `detection_timeout` | `/api/v1/detect` タイムアウト |

---

<a id="python-http-客户端"></a>

## 11. Python クライアント例

クライアント側で `httpx` を導入してください：

```python
from pathlib import Path
import httpx

photo = Path("photo.jpg")
with photo.open("rb") as handle:
    response = httpx.post(
        "http://127.0.0.1:8000/v1/recognize",
        headers={"Authorization": "Bearer replace-with-your-key"},
        files={"file": (photo.name, handle, "application/octet-stream")},
        params={"top_k": 5},
        timeout=60,
    )
response.raise_for_status()
for face in response.json()["faces"]:
    print(face["bbox"], face["status"], face["identity"], face["candidates"])
```

---

<a id="部署与验证"></a>

## 12. 配備と検証

- **サーバー配備**：Docker・オフライン手順は [Linux 配備ガイド](DEPLOY_LINUX.ja.md) を参照してください。
- **セキュリティ**：既定は `127.0.0.1` のみ。外部公開時は `SEIYUU_FACEID_API_KEY` と HTTPS リバースプロキシを使用してください（CORS は既定無効）。
- **ワーカー数**：まずは 1 ワーカーから開始してください（各ワーカーが約 415 MiB の重みと推論メモリを消費）。
- **テスト**：
  ```bash
  uv run pytest
  uv run ruff check .
  uv pip check
  ```
- **参考**：[FastAPI ファイルアップロード](https://fastapi.tiangolo.com/tutorial/request-files/) · [Uvicorn 設定](https://uvicorn.dev/settings/)。
