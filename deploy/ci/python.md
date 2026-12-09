# Native Python Service Deployment Bundle (CI Artifact)

[English](python.md) | [简体中文](python.zh-CN.md) | [日本語](python.ja.md)

Contains the locked Python API source, `uv.lock`, configs, and `systemd` unit template (excludes models and API keys; pinned model checksums are in `release/model-source.json`).

**Prerequisites**: Linux, [uv](https://docs.astral.sh/uv/), Python 3.13 (API runtime), and Python 3.11+ (initial model downloader).

## 1. Install OpenCV System Libraries

On Debian / Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates libgl1 libglib2.0-0 libgomp1
```

*(Other distributions must provide equivalent OpenGL, GLib, and OpenMP libraries or `import cv2` will fail.)*

## 2. Verify, Fetch Models & Start

Run inside the extracted directory:

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
uv sync --locked --no-dev --extra api --python 3.13

export SEIYUU_FACEID_API_KEY='replace-with-your-random-key'
SEIYUU_FACEID_CONFIG=configs/n150.yaml \
  uv run --no-sync uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 127.0.0.1 --port 8000 --workers 1
```

- **Offline models**: Run `python3 tools/fetch_models.py --archive /path/to/downloaded-models.tar.gz` (or copy `models/`). Initial `uv sync` still requires network access.
- **Endpoints**: Serves the HTTP API and `/docs` by default. `configs/n150.yaml` keeps original models/thresholds without C++ FTZ/DAZ acceleration.

## 3. Production systemd Setup

1. Place this directory at `/opt/seiyuu-faceid` and create the `faceid` user with read access to code, `models/`, and `.venv`.
2. Copy `deploy/faceid-native.env.example` to `/etc/seiyuu-faceid.env` (`root:root`, mode `0600`) and set `SEIYUU_FACEID_API_KEY`.
3. Install `deploy/seiyuu-faceid.service` to `/etc/systemd/system/`, run `sudo systemctl daemon-reload`, and `sudo systemctl enable --now seiyuu-faceid.service`. (The unit disables the upload home page by default.)

See [API Documentation](../../docs/API.md) for the complete interface contract.
