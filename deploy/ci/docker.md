# Docker Compose Deployment Bundle (CI Artifact)

[English](docker.md) | [简体中文](docker.zh-CN.md) | [日本語](docker.ja.md)

**Prerequisites**: Docker Engine + Docker Compose v2 (`linux/amd64` or `linux/arm64`) and Python 3.11+ for initial model download.

- `.env.example` pins the exact Docker Hub image tag for this commit (Python API + `/docs`; upload home page disabled by default).
- Looking for the fast native C++/Go runtime? Download the `native-linux-amd64` CI artifact instead.

## 1. Verify Bundle, Fetch Models & Configure `.env`

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
cp .env.example .env
chmod 600 .env
```

*(Offline models? Run `python3 tools/fetch_models.py --archive /path/to/models.tar.gz`, or copy a pre-downloaded `models/` directory.)*

Generate a key with `openssl rand -hex 32` and set `SEIYUU_FACEID_API_KEY=` in `.env`.

## 2. Pull & Start

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# Expected: {"status":"ready"}
```

- **Intel N150 CPU-saving thread preset** (Python runtime; does not enable native FTZ/DAZ):
  ```bash
  docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
  ```
- **Fully offline image load**: Export a matching image with `docker save` on a connected host, import with `docker load` on the target host, then run `docker compose up -d --pull never --wait --wait-timeout 180`.

See [API Documentation](../../docs/API.md) for endpoints, authentication, and limits.
