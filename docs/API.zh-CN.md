# Seiyuu FaceID HTTP API 参考文档

[English](API.md) | [简体中文](API.zh-CN.md) | [日本語](API.ja.md)

**Seiyuu FaceID** 本地 HTTP 服务的完整接口契约（同时适用于 Python FastAPI 运行时与原生 C++/Go 运行时）。所有检测与识别均通过本地 SCRFD + AdaFace IR101 + InsightFace R50 在 CPU 上完成，不调用任何外部服务。

---

<a id="安装与启动"></a>

## 1. 快速启动与配置

在项目根目录运行（确保已准备好 `models/det_500m.onnx` 与 `models/selected/`，可先运行 `python3 tools/fetch_models.py` 自动下载校验）：

```bash
uv sync --locked --extra api --extra web --extra dev
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

进程启动时会一次性加载并校验模型 SHA-256；配置或模型缺失、校验失败会直接退出，不会误报启动成功。

### 内置页面与文档（Python 运行时）

- **服务基址**：`http://127.0.0.1:8000`
- **极简上传测试页**：`/`（单图识别/检测、多图自动批量识别，可通过 `SEIYUU_FACEID_SERVE_UI=0` 关闭）
- **交互文档**：`/docs`（Swagger UI）、`/redoc`（ReDoc）、`/openapi.json`

### 环境变量

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `SEIYUU_FACEID_CONFIG` | `configs/default.yaml` | YAML 配置文件路径（相对路径基于启动目录解析） |
| `SEIYUU_FACEID_API_KEY` | *（未设置）* | 可选 Bearer 密钥；设置后所有 `/v1/*` 与 `/api/v1/detect` 必须携带 `Authorization: Bearer <密钥>`，健康检查与文档免鉴权 |
| `SEIYUU_FACEID_SERVE_UI` | `1` | 设为 `0` 时关闭 `/` 上传首页，仅提供 API 与接口文档 |

关闭首页并允许局域网通过服务器可达 IP 访问：

```bash
SEIYUU_FACEID_SERVE_UI=0 uv run --extra api uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 0.0.0.0 --port 8000
```

*（客户端请访问 `http://<服务器可达IP>:8000`，不要直接请求 `0.0.0.0`。）*

---

<a id="接口一览"></a>

## 2. 接口一览

| 方法 | 路径 | 鉴权 | 用途 |
| --- | --- | :---: | --- |
| `GET` | `/health` | 否 | 进程存活检查 |
| `GET` | `/ready` | 否 | 模型就绪检查 |
| `GET` | `/v1/model` | 是 | 查询模型标识、内置身份列表、默认参数与上传限制 |
| `POST` | `/api/v1/detect` | 是 + 本机/私网 | 同机服务快速检测有无人脸（`has_face`、`face_count`、`faces`） |
| `POST` | `/v1/detect` | 是 | 仅返回人脸框、检测分数与五点关键点 |
| `POST` | `/v1/recognize` | 是 | 单图检测与身份识别 |
| `POST` | `/v1/recognize/batch` | 是 | 多图按序批量识别（单次最多 8 张） |

---

<a id="图片与参数约定"></a>

## 3. 上传限制与参数约定

| 规则 | 约定内容 |
| --- | --- |
| **上传格式** | `multipart/form-data`（单图字段 `file`，批量重复字段 `files`）；不接受服务器路径、图片 URL 或 Base64 JSON |
| **支持图片** | 静态 **JPEG / PNG / WebP**（按实际文件内容判定，拒绝动图/APNG）；自动应用 EXIF 方向，灰度与透明图转为三通道 |
| **体积与像素上限** | 单文件 **10 MiB**（`10,485,760` 字节）· 单图 **2,000 万像素**（解码前校验）· 单批最多 **8 张** · 整请求上限 **81 MiB** |
| **坐标系** | EXIF 修正后以左上角为原点、单位像素；`bbox` 为 `[x1, y1, x2, y2]`；五点关键点依次为左眼、右眼、鼻尖、左嘴角、右嘴角 |
| **单次查询覆盖** | 识别接口支持 `top_k`（`1–50`，默认 `5`）与 `probability_threshold`（`0–1`，默认 `0.95`），仅对当前请求生效 |
| **隐私与耗时** | 上传图片不会写入训练集，临时文件在请求结束后关闭；`processing_ms` 仅含解码与推理，不含上传与排队耗时 |

---

<a id="健康检查"></a>

## 4. 健康检查

```bash
curl --fail http://127.0.0.1:8000/health   # -> {"status": "ok"}
curl --fail http://127.0.0.1:8000/ready    # -> {"status": "ready"}
```

模型未就绪时 `/ready` 返回 HTTP `503`（`model_unavailable`）。推理期间两个探针均保持及时响应。

---

<a id="同机服务的人脸检测"></a>

## 5. 同机服务人脸存在检测（`POST /api/v1/detect`）

Python 与 C++/Go 运行时均支持，直接复用常驻 SCRFD 检测器。可选参数 `score_threshold`（`0 < value ≤ 1`，默认使用 `detector.score_threshold`，当前为 `0.50`）。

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

无达标人脸时仍返回 HTTP `200` 及 `{"has_face":false,"face_count":0,"faces":[]}`（不受身份、清晰度或识别概率影响）。

### 专用配置项

| 配置项 | 默认值 | 说明 |
| --- | ---: | --- |
| `SEIYUU_FACEID_DETECT_MAX_PIXELS` | `20000000` | 最大宽×高像素上限（解码前检查；单文件仍限 10 MiB） |
| `detector.max_long_edge` | `1920` | 长边超出时等比缩放后检测 |
| `SEIYUU_FACEID_DETECT_TIMEOUT_MS` | `5000` | 收到请求头后的总毫秒预算（上传+排队+解码+推理），超时返回 HTTP `503` `detection_timeout` |
| `SEIYUU_FACEID_DETECT_CLIENT_CIDR` | *（空）* | 默认允许 IPv4/IPv6 回环地址；同机容器调用可额外授权一个私网地址或子网（如 `172.29.0.3/32`） |

> [!WARNING]
> 请勿将 `/api/v1/detect` 暴露在公网反向代理中，因为本机反代连接来源通常属于回环地址。

请求状态与耗时记录在 `seiyuu_faceid.api.detection`（Python，INFO 级别）。

---

<a id="模型信息"></a>

## 6. 模型信息（`GET /v1/model`）

```bash
curl --fail http://127.0.0.1:8000/v1/model \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY"
```

返回 `model_id`（分类头资产 SHA-256）、`recognition_id`（模型与默认配置组合标识）、`class_count`、`class_names`、`defaults`（`top_k`、`probability_threshold`）、`limits`（`max_upload_bytes`、`max_request_bytes`、`max_image_pixels`、`max_batch_size`）及 `supported_formats`（`["JPEG", "PNG", "WEBP"]`）。

---

<a id="单图识别"></a>

## 7. 单图识别（`POST /v1/recognize`）

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

# 单次覆盖 top_k 与阈值
curl --fail-with-body \
  'http://127.0.0.1:8000/v1/recognize?top_k=3&probability_threshold=0.98' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

HTTP `200` 响应示例（数值为示意）：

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

未检测到人脸时返回 HTTP `200` 及 `face_count: 0`、`faces: []`。

| 状态 / 字段 | 含义 |
| --- | --- |
| `recognized` | 通过质量检查且最高类别概率达标，`identity` 为识别结果 |
| `review` + `low_probability` | 最高概率不足，`identity: null`，保留排序后的 `candidates` |
| `review` + `quality_rejected` | 人脸过小或模糊，`identity: null`，无候选 |
| `quality_reasons` | 可能包含 `face_too_small` 或 `too_blurry` |
| `score_type` | `class_probability`（内置已知身份集合内的闭集概率） |

> [!IMPORTANT]
> 闭集类别概率不能证明任意上传图片中的人物一定属于内置身份；未知人物与角色图的拒识未单独标定。

---

<a id="仅检测"></a>

## 8. 仅人脸检测（`POST /v1/detect`）

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/detect \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

顶层结构同 `/v1/recognize`，每张人脸包含：

```json
{
  "bbox": [100.0, 120.0, 300.0, 340.0],
  "detector_score": 0.89,
  "landmarks": [[150.0, 180.0], [250.0, 180.0], [200.0, 230.0],
                [160.0, 280.0], [240.0, 280.0]]
}
```

不做身份分类，也不做人脸质量拒识（检测到的小人脸也会返回）。

---

<a id="批量识别"></a>

## 9. 批量识别（`POST /v1/recognize/batch`）

```bash
curl --fail-with-body 'http://127.0.0.1:8000/v1/recognize/batch?top_k=3' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'files=@photo1.jpg' -F 'files=@photo2.png'
```

返回 HTTP `200` 及按上传顺序排列的 `{"results": [...]}`（每项附带从 0 开始的 `index`，同名文件不合并）。单张图片损坏、不支持、空文件或超限时仅在该位置记录错误，不影响同批其余图片：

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

超出批大小（1–8）或整请求上限、参数非法或鉴权失败会在推理前拒绝整个请求；推理中发生模型异常返回整请求 HTTP `500`。

---

<a id="错误格式"></a>

## 10. 错误格式与错误码

所有错误均采用 `{"error": {"code": "...", "message": "..."}}`（参数校验错误另附 `details: [{"field", "message"}]`，绝不回显图片内容、密钥或服务器路径）。

| HTTP | code | 触发条件 |
| ---: | --- | --- |
| 400 | `empty_file` | 上传文件为空 |
| 400 | `invalid_image` | 图片损坏或无法解码 |
| 400 | `bad_request` | 非法 multipart 数据或请求头 |
| 401 | `unauthorized` | 开启鉴权后缺少或提供无效 Bearer 密钥 |
| 403 | `internal_only` | 连接来源未被授权调用 `/api/v1/detect` |
| 404 | `not_found` | 路由不存在 |
| 405 | `method_not_allowed` | HTTP 方法不匹配 |
| 413 | `file_too_large` | 单文件超过 10 MiB |
| 413 | `request_too_large` | 整请求体超过 81 MiB（流式实时计数） |
| 413 | `image_too_large` | 图片超过接口像素上限 |
| 415 | `unsupported_image` | 动图或非 JPEG/PNG/WebP 格式 |
| 422 | `validation_error` | 缺字段、参数越界或批量数量不在 1–8 |
| 500 | `internal_error` | 推理或服务内部异常（详细堆栈仅输出到服务端日志） |
| 503 | `model_unavailable` | 模型未就绪 |
| 503 | `detection_timeout` | `/api/v1/detect` 超出请求预算时间 |

---

<a id="python-http-客户端"></a>

## 11. Python 调用示例

客户端需安装 `httpx`：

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

## 12. 生产部署与验证

- **服务器部署**：Docker Compose 与离线迁移见 [Linux 部署指南](DEPLOY_LINUX.zh-CN.md)。
- **安全建议**：默认仅监听本机 `127.0.0.1`；跨机或公网暴露请启用 `SEIYUU_FACEID_API_KEY` 并前置 HTTPS 反向代理（默认关闭 CORS）。
- **并发与内存**：建议从 1 个 Worker 起步（每个 Worker 独立加载约 415 MiB 权重及推理内存）；单进程内推理串行执行，健康检查不阻塞。
- **自动化检查**：
  ```bash
  uv run pytest
  uv run ruff check .
  uv pip check
  ```
- **框架参考**：[FastAPI 文件上传](https://fastapi.tiangolo.com/tutorial/request-files/) · [Uvicorn 配置](https://uvicorn.dev/settings/)。
