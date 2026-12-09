# Independent Linux Deployment Bundle

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

This self-contained bundle includes verified models, configuration, and Docker Compose files. Once started, detection, alignment, and identity recognition run **100% locally on CPU** — no host Python, PyPI, development machine, or external API required.

**Prerequisites**: Docker Engine + Docker Compose v2 (matching the image architecture: `linux/amd64` or `linux/arm64` from `tano26/seiyuu-faceid`).

---

<a id="启动"></a>

## 1. Quick Start

Run all commands inside this extracted directory.

### Verify & Configure `.env`

```bash
sha256sum --check SHA256SUMS
cp .env.example .env
chmod 600 .env
```

Generate a random API key with `openssl rand -hex 32` and set `SEIYUU_FACEID_API_KEY=` in `.env`. By default the service listens on `0.0.0.0:8000` (adjust `FACEID_BIND_ADDRESS` and `FACEID_PORT` in `.env` as needed).

### Start the Service

**Standard (pull image from Docker Hub):**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# Expected: {"status":"ready"}
```

**Fully Offline (if this bundle includes `image.tar`):**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
```

**Intel N150 + 8 GB CPU-saving preset (optional):**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!NOTE]
> - `compose.yaml` disables automatic image pulls (`pull_policy: never`), so restarts and recreations work offline. Only run `docker compose pull --policy always` during initial setup or upgrades.
> - Both the host and container must have read access to `models/` and `configs/default.yaml`.
> - If initial model loading exceeds 180 seconds, check `docker compose logs faceid` before increasing `--wait-timeout`.

---

<a id="远程调用"></a>

## 2. Test from a Client

Use the same API key configured in `.env`:

```bash
export FACEID_URL='http://<server-ip>:8000'
export FACEID_API_KEY='<your-api-key>'

curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

Open the configured port in your firewall and use an **HTTPS reverse proxy** for public traffic. See [API.md](../docs/API.md) for all endpoints and error codes. Swagger UI is at `/docs`; the upload home page is disabled by default.

---

<a id="运维"></a>

## 3. Operations & Migration

| Task | Command |
| --- | --- |
| Status | `docker compose ps` |
| Recent logs | `docker compose logs --tail 100 faceid` |
| Live CPU / RAM | `docker stats --no-stream` |
| Apply config / model changes | `docker compose restart faceid` |
| Apply `.env` changes | `docker compose up -d --force-recreate` |
| Upgrade image | Back up `FACEID_IMAGE` in `.env` → `docker compose pull --policy always && docker compose up -d` |
| Stop service | `docker compose down` |

- **Capacity**: Runs CPU-only with 1 worker; 2 cores / 4 GiB RAM is a planning starting point (~417 MiB weights on disk, runtime memory higher). Multi-face photos take longer.
- **Intel N150 preset**: Keeps FP32 weights and parallel dual backbones with 1 thread per backbone and spinning disabled; see the [N150 Guide](../docs/N150.md).
- **Recovery**: `unless-stopped` restarts on crashes or host reboots (`unhealthy` status alone does not trigger a restart).
- **Backup & Terms**: Back up this entire directory to migrate. Keep local models within your intended access scope; see `models/selected/MODEL_CARD.md` and `manifest.json` for upstream sources and terms.
