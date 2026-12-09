# Linux Deployment Guide (Docker & Offline)

[English](DEPLOY_LINUX.md) | [简体中文](DEPLOY_LINUX.zh-CN.md) | [日本語](DEPLOY_LINUX.ja.md)

Deploy **Seiyuu FaceID** on any Linux server (`amd64` or `arm64`) with Docker Compose. All detection, alignment, and identity classification runs **100% locally on CPU** — no GPU, no PyPI access at runtime, and no connection to your development machine or external APIs.

> [!TIP]
> **Looking for a different setup?**
> - No Docker? See [Native Python + systemd Deployment](DEPLOY_NATIVE_LINUX.md).
> - Zero-Python or Intel N150 fast path (`--flush-denormals`)? See [C++ / Go Native Deployment](NATIVE_CPP_GO.md).
> - Tuning CPU/latency on Intel N150 + 8 GB? See the [Intel N150 Guide](N150.md).

---

## Prerequisites & Sizing

| Requirement | Recommendation |
| --- | --- |
| **OS & Architecture** | Linux `x86_64` (`linux/amd64`) or `aarch64` (`linux/arm64`) — check with `uname -m` |
| **Software** | Docker Engine + Docker Compose v2 |
| **Starting Capacity** | 2 CPU cores, 4 GiB RAM (planning starting point; measure on your target host) |
| **Disk** | ~417 MiB for model weights + container image space |
| **Accelerator** | CPU only (a server GPU is not used automatically) |

> [!NOTE]
> The default configuration runs 1 worker with 2 intra-op threads per backbone in parallel (~4 compute threads peak). On a 2-core host or tight CPU quota, try setting `runtime.parallel_backbones: false` or `runtime.intra_op_threads: 1` (or use `configs/n150.yaml`) and measure on your server.

---

## Choose Your Deployment Path

| Path | When to Use | What You Need |
| --- | --- | --- |
| **A. Online Server (Fastest)** | Server can pull from Docker Hub | Model bundle + `compose.yaml` + `.env` |
| **B. Offline / Air-Gapped Server** | Server has **no** internet / Docker Hub access | Self-contained `.tar.gz` bundle with `image.tar` |

---

<a id="1-通过-github-actions-发布到-docker-hub"></a>

## Step 1: Docker Hub Image (CI Auto-Publish)

Pre-built multi-architecture images (`linux/amd64`, `linux/arm64`) are published to [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid) via `.github/workflows/ci.yml`.

If you maintain your own fork:

1. Add `DOCKERHUB_TOKEN` in GitHub [Actions Secrets](https://github.com/AhsokaTano26/Seiyuu-FaceID/settings/secrets/actions) (username is fixed as `tano26` in the workflow).
2. Push to `main` (or trigger `CI and Docker Hub` manually). Pull requests run lint and tests only and do not push images.

| Trigger | Published Image Tags |
| --- | --- |
| Push or manual run on `main` | `latest`, `sha-<full-commit-sha>` |
| Version tag (e.g. `v0.1.0`) | `0.1.0`, `sha-<full-commit-sha>` (does **not** overwrite `latest`) |

> [!NOTE]
> Image builds install locked API-only dependencies from `uv.lock` (no Streamlit, training, or test extras) and **never** include model weights, `.env`, or private data. Models are mounted read-only at runtime.

---

<a id="2-生成模型和部署配置包"></a>

## Step 2: Prepare the Deployment Bundle

Because model weights are excluded from Git, package the verified models and Compose files on a machine that has the complete model directory:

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

### Path A: Standard Bundle (Server Pulls Image from Docker Hub)

Uses only the Python standard library — verifies SHA-256 checksums for all four model files and writes `SHA256SUMS`:

```bash
python3 tools/package_deployment.py \
  --output dist/seiyuu-faceid-deployment

tar -C dist -czf dist/seiyuu-faceid-deployment.tar.gz seiyuu-faceid-deployment
```

### Path B: Fully Offline Bundle (Includes `image.tar`)

On an internet-connected machine, export the image matching your server's architecture (`x86_64` → `linux/amd64`, `aarch64` → `linux/arm64`):

```bash
docker pull --platform linux/amd64 tano26/seiyuu-faceid:latest
mkdir -p dist
docker image save --output dist/image-linux-amd64.tar tano26/seiyuu-faceid:latest

python3 tools/package_deployment.py \
  --image-tar dist/image-linux-amd64.tar \
  --output dist/seiyuu-faceid-offline

tar -C dist -czf dist/seiyuu-faceid-offline.tar.gz seiyuu-faceid-offline
```

Copy the resulting `.tar.gz` archive to your target Linux server (e.g., via `scp`).

---

<a id="3-在目标-linux-服务器启动"></a>

## Step 3: Start the Service on Linux

### 1. Unpack, Verify & Configure `.env`

```bash
tar -xzf seiyuu-faceid-deployment.tar.gz
cd seiyuu-faceid-deployment

# Verify integrity of every bundled file
sha256sum --check SHA256SUMS

# Create .env and lock permissions
cp .env.example .env
chmod 600 .env
```

Generate a strong random API key and write it to `SEIYUU_FACEID_API_KEY=` in `.env`:

```bash
openssl rand -hex 32
```

Key `.env` options:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SEIYUU_FACEID_API_KEY` | *(required)* | Bearer token required for `/v1/*` and `/api/v1/detect` |
| `FACEID_IMAGE` | `tano26/seiyuu-faceid:latest` | Pin to a version or `sha-<commit>` tag for production |
| `FACEID_BIND_ADDRESS` | `0.0.0.0` | Set to `127.0.0.1` when placing behind Nginx / Caddy HTTPS proxy |
| `FACEID_PORT` | `8000` | Host listening port |

### 2. Start & Verify Readiness

**Online server (Path A):**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# Expected: {"status":"ready"}
```

**Offline server (Path B — with `image.tar`):**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# Expected: {"status":"ready"}
```

**Intel N150 + 8 GB CPU-saving preset (optional):**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!IMPORTANT]
> - `compose.yaml` sets `pull_policy: never` so subsequent restarts and recreations work completely offline. Only run `docker compose pull --policy always` when installing or upgrading.
> - Container UID `10001` must have read access to `models/` and `configs/default.yaml`. `package_deployment.py` sets permissions automatically; if you copy models manually, preserve world-readable file (`0644`) and directory (`0755`) permissions.

### 3. Test from a Remote Client

```bash
export FACEID_URL='http://<server-ip>:8000'
export FACEID_API_KEY='<your-api-key>'

# Check loaded model & identity count
curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

# Run single-image recognition
curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

Open the chosen port in your firewall / security group, and always put an **HTTPS reverse proxy** in front of public-facing deployments. See [API Reference](API.md) for all endpoints and error codes.

---

<a id="4-检查和维护"></a>

## Step 4: Operations & Troubleshooting

### Day-2 Command Cheat Sheet

| Action | Command |
| --- | --- |
| Check container status | `docker compose ps` |
| View recent logs | `docker compose logs --tail 100 faceid` |
| Inspect live CPU & memory | `docker stats --no-stream` |
| Apply `configs/*.yaml` or model changes | `docker compose restart faceid` |
| Apply `.env` changes | `docker compose up -d --force-recreate` |
| Upgrade to a newer image | `docker compose pull --policy always && docker compose up -d` |
| Stop and remove container | `docker compose down` |

### Production Acceptance Checklist

Before serving traffic, verify:

- [ ] `GET /ready` returns `{"status":"ready"}`
- [ ] Authenticated `GET /v1/model` returns expected `model_id` and `class_count`
- [ ] `POST /v1/recognize` identifies a known test photo correctly
- [ ] Unauthenticated `POST /v1/recognize` returns HTTP `401`
- [ ] Service recovers cleanly after `docker compose restart faceid`
- [ ] Memory and latency measured on target host (`docker stats --no-stream`)

> [!NOTE]
> - `restart: unless-stopped` recovers from process crashes and host reboots, but an `unhealthy` health check alone does not trigger a restart.
> - Back up the entire deployment directory (including `.env` and `models/`) to migrate cleanly to another server.
> - Model files are ~417 MiB on disk; runtime RAM is higher, and adding extra Uvicorn workers multiplies model memory usage.

### References

- [uv Docker Integration](https://docs.astral.sh/uv/guides/integration/docker/) · [Docker Actions Multi-Registry Push](https://docs.docker.com/build/ci/github-actions/push-multi-registries/) · [Compose Env Interpolation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/) · [Compose Services Reference](https://docs.docker.com/reference/compose-file/services/)
