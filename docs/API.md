# Seiyuu FaceID HTTP API Reference

[English](API.md) | [简体中文](API.zh-CN.md) | [日本語](API.ja.md)

Complete contract for the local **Seiyuu FaceID** HTTP service (supported by both the Python FastAPI runtime and the native C++/Go runtime). All detection and recognition run locally on CPU via SCRFD + AdaFace IR101 + InsightFace R50 with zero external API calls.

---

<a id="安装与启动"></a>

## 1. Quick Start & Configuration

Run from the project root (make sure `models/det_500m.onnx` and `models/selected/` exist — run `python3 tools/fetch_models.py` if needed):

```bash
uv sync --locked --extra api --extra web --extra dev
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Models are loaded and SHA-256-verified once at startup; missing or invalid assets fail startup immediately.

### Built-in Routes (Python Runtime)

- **Base URL**: `http://127.0.0.1:8000`
- **Upload Test Page**: `/` — single or multi-image upload with optional key/parameter controls (disable via `SEIYUU_FACEID_SERVE_UI=0`)
- **Interactive Docs**: `/docs` (Swagger UI), `/redoc` (ReDoc), `/openapi.json` (OpenAPI schema)

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `SEIYUU_FACEID_CONFIG` | `configs/default.yaml` | Path to YAML config (relative paths resolve from startup directory) |
| `SEIYUU_FACEID_API_KEY` | *(unset)* | Optional Bearer token; when set, required on all `/v1/*` and `/api/v1/detect` routes (`Authorization: Bearer <key>`). Health checks and docs never require a key. |
| `SEIYUU_FACEID_SERVE_UI` | `1` | Set to `0` to disable the `/` upload test page (API + docs only) |

To listen on LAN interfaces without the upload UI:

```bash
SEIYUU_FACEID_SERVE_UI=0 uv run --extra api uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 0.0.0.0 --port 8000
```

*(Clients connect to `http://<reachable-server-ip>:8000`, never `0.0.0.0`.)*

---

<a id="接口一览"></a>

## 2. Endpoints at a Glance

| Method | Path | Auth | Purpose |
| --- | --- | :---: | --- |
| `GET` | `/health` | No | Process liveness |
| `GET` | `/ready` | No | Model readiness |
| `GET` | `/v1/model` | Yes | Model IDs, identity list, defaults, and upload limits |
| `POST` | `/api/v1/detect` | Yes + Local/CIDR | Fast same-host face-presence check (`has_face`, `face_count`, `faces`) |
| `POST` | `/v1/detect` | Yes | Face bounding boxes, scores, and 5 facial landmarks |
| `POST` | `/v1/recognize` | Yes | Single-image face detection and identity recognition |
| `POST` | `/v1/recognize/batch` | Yes | Multi-image recognition in upload order (up to 8 images) |

---

<a id="图片与参数约定"></a>

## 3. Upload Limits & Conventions

| Rule | Value / Behavior |
| --- | --- |
| **Content Type** | `multipart/form-data` (`file` for single-image; repeated `files` for batch). Server paths, URLs, and Base64 JSON are not accepted. |
| **Formats** | Static **JPEG, PNG, WebP** (verified by actual file bytes, not extension/MIME). Animated images (GIF/WebP/APNG) are rejected. EXIF orientation is applied automatically; grayscale/alpha images are converted to 3 channels. |
| **Size Limits** | **10 MiB** (`10,485,760` bytes) per file · **20,000,000 pixels** max per image (checked before decode) · **8 images** max per batch · **81 MiB** max total HTTP body. |
| **Coordinates** | Pixel origin at upper-left after EXIF correction. `bbox`: `[x1, y1, x2, y2]`. 5 landmarks: `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]`. |
| **Per-Request Overrides** | Recognition endpoints accept `top_k` (`1–50`, default `5`) and `probability_threshold` (`0–1`, default `0.95`) as query parameters without mutating global config. |
| **Privacy & Timing** | Uploads are never added to training datasets; temporary multipart files are closed when the request ends. `processing_ms` measures decode + inference only (excludes upload and queueing). |

---

<a id="健康检查"></a>

## 4. Health & Readiness

```bash
curl --fail http://127.0.0.1:8000/health   # -> {"status": "ok"}
curl --fail http://127.0.0.1:8000/ready    # -> {"status": "ready"}
```

If models are not ready, `/ready` returns HTTP `503` with `model_unavailable`. Both endpoints stay responsive while inference is running.

---

<a id="同机服务的人脸检测"></a>

## 5. Same-Host Face Presence Detection (`POST /api/v1/detect`)

Supported by both Python and C++/Go runtimes. Reuses the loaded SCRFD detector for fast face-presence checks. Accepts optional `score_threshold` (`0 < value ≤ 1`, defaults to `detector.score_threshold`, currently `0.50`).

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

When no face passes the threshold, returns HTTP `200` with `{"has_face":false,"face_count":0,"faces":[]}` (identity, sharpness, and classification probability are not evaluated).

### Endpoint-Specific Settings

| Setting | Default | Effect |
| --- | ---: | --- |
| `SEIYUU_FACEID_DETECT_MAX_PIXELS` | `20000000` | Max accepted width × height (checked before decode; per-file limit remains 10 MiB) |
| `detector.max_long_edge` | `1920` | Shared detector scales images whose long edge exceeds this limit |
| `SEIYUU_FACEID_DETECT_TIMEOUT_MS` | `5000` | Total millisecond budget (upload + queue + decode + inference); timeout returns HTTP `503` `detection_timeout` |
| `SEIYUU_FACEID_DETECT_CLIENT_CIDR` | *(empty)* | IPv4/IPv6 loopback is always allowed; optionally authorize one private address/subnet for same-host containers (e.g. `172.29.0.3/32`) |

> [!WARNING]
> Exclude `/api/v1/detect` from public reverse proxies — a local proxy connects from `127.0.0.1` and would otherwise satisfy the loopback check.

Detection status and latency are logged at `INFO` level under `seiyuu_faceid.api.detection` (Python).

---

<a id="模型信息"></a>

## 6. Model Metadata (`GET /v1/model`)

```bash
curl --fail http://127.0.0.1:8000/v1/model \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY"
```

Returns `model_id` (classifier asset SHA-256), `recognition_id` (model + runtime config ID), `class_count`, `class_names`, `defaults` (`top_k`, `probability_threshold`), `limits` (`max_upload_bytes`, `max_request_bytes`, `max_image_pixels`, `max_batch_size`), and `supported_formats` (`["JPEG", "PNG", "WEBP"]`).

---

<a id="单图识别"></a>

## 7. Single-Image Recognition (`POST /v1/recognize`)

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

# Override top_k and threshold for this request only
curl --fail-with-body \
  'http://127.0.0.1:8000/v1/recognize?top_k=3&probability_threshold=0.98' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

Example HTTP `200` response (illustrative values):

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

Images with no detected faces return HTTP `200` with `face_count: 0` and `faces: []`.

| Status / Field | Meaning |
| --- | --- |
| `recognized` | Passed quality gate and top probability ≥ threshold (`identity` populated) |
| `review` + `low_probability` | Top probability below threshold (`identity: null`, ranked `candidates` retained) |
| `review` + `quality_rejected` | Face too small or too blurry (`identity: null`, `candidates: []`) |
| `quality_reasons` | List containing `face_too_small` and/or `too_blurry` |
| `score_type` | `class_probability` — closed-set probability over built-in identities |

> [!IMPORTANT]
> Closed-set class probability does not verify that an arbitrary upload depicts a known person. Open-set unknown-person and character-artwork rejection are not calibrated.

---

<a id="仅检测"></a>

## 8. Detection Only (`POST /v1/detect`)

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/detect \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

Returns the same top-level envelope as `/v1/recognize`, with each face containing:

```json
{
  "bbox": [100.0, 120.0, 300.0, 340.0],
  "detector_score": 0.89,
  "landmarks": [[150.0, 180.0], [250.0, 180.0], [200.0, 230.0],
                [160.0, 280.0], [240.0, 280.0]]
}
```

Does not perform classification or quality rejection (small faces are returned if detected).

---

<a id="批量识别"></a>

## 9. Batch Recognition (`POST /v1/recognize/batch`)

```bash
curl --fail-with-body 'http://127.0.0.1:8000/v1/recognize/batch?top_k=3' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'files=@photo1.jpg' -F 'files=@photo2.png'
```

Returns HTTP `200` with `{"results": [...]}` in upload order (each entry carries a zero-based `index`; duplicate filenames are kept separate). Per-file issues (corrupt, unsupported, empty, oversized) report an inline error at that index while remaining images still succeed:

```json
{
  "results": [
    {
      "index": 0,
      "filename": "broken.jpg",
      "error": {"code": "invalid_image", "message": "Could not decode image."}
    }
  ]
}
```

Batch-level violations (count > 8, body > 81 MiB, invalid params, failed auth) reject the entire request before inference; an unexpected model error returns HTTP `500`.

---

<a id="错误格式"></a>

## 10. Error Codes

All error responses follow `{"error": {"code": "...", "message": "..."}}` (validation errors also include `details: [{"field", "message"}]` and never echo image bytes, keys, or server paths).

| HTTP | Code | Cause |
| ---: | --- | --- |
| 400 | `empty_file` | Uploaded file is 0 bytes |
| 400 | `invalid_image` | Corrupt or undecodable image |
| 400 | `bad_request` | Malformed multipart payload or headers |
| 401 | `unauthorized` | Missing or invalid Bearer key |
| 403 | `internal_only` | Client IP not authorized for `/api/v1/detect` |
| 404 | `not_found` | Unknown route |
| 405 | `method_not_allowed` | Wrong HTTP method |
| 413 | `file_too_large` | Single file exceeds 10 MiB |
| 413 | `request_too_large` | Request body exceeds 81 MiB (counted while streaming) |
| 413 | `image_too_large` | Image exceeds endpoint pixel limit |
| 415 | `unsupported_image` | Animated image or unsupported format (only static JPEG/PNG/WebP) |
| 422 | `validation_error` | Missing fields, out-of-range parameters, or batch size outside 1–8 |
| 500 | `internal_error` | Unexpected server/inference error (stack trace in server logs only) |
| 503 | `model_unavailable` | Models not ready |
| 503 | `detection_timeout` | `/api/v1/detect` exceeded request deadline |

---

<a id="python-http-客户端"></a>

## 11. Python Client Example

Requires `httpx` on the client:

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

## 12. Production Notes & Verification

- **Server Deployment**: See [Linux Deployment Guide](DEPLOY_LINUX.md) for Docker Compose, offline bundles, and production setup.
- **Security**: Default listener is local only (`127.0.0.1`). For LAN/public access, enable `SEIYUU_FACEID_API_KEY` and terminate TLS at a reverse proxy (CORS is disabled by default).
- **Concurrency**: Start with 1 worker (~415 MiB weights per worker plus runtime RAM). Inference runs serially in a thread pool while `/health` and `/ready` remain non-blocking.
- **Automated Checks**:
  ```bash
  uv run pytest
  uv run ruff check .
  uv pip check
  ```
- **Framework Docs**: [FastAPI File Uploads](https://fastapi.tiangolo.com/tutorial/request-files/) · [Uvicorn Settings](https://uvicorn.dev/settings/).
