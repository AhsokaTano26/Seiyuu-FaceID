# Bare-Metal Linux Deployment (Python + systemd)

[English](DEPLOY_NATIVE_LINUX.md) | [简体中文](DEPLOY_NATIVE_LINUX.zh-CN.md) | [日本語](DEPLOY_NATIVE_LINUX.ja.md)

Run the Python FastAPI service directly on **Debian / Ubuntu (`amd64`)** under `systemd` — no Docker required. All inference still runs natively inside ONNX Runtime's C++ engine.

> [!TIP]
> - Want container isolation or offline `.tar.gz` bundles? See [Docker & Offline Deployment](DEPLOY_LINUX.md).
> - Want a zero-Python binary with N150 FTZ/DAZ acceleration? See [C++ / Go Native Deployment](NATIVE_CPP_GO.md).
> - Running on Intel N150 + 8 GB? Start with `configs/n150.yaml` (see the [Intel N150 Guide](N150.md)).

---

<a id="安装代码运行时和模型"></a>

## Step 1: Install System Packages, Code & Models

First, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and place the binary at `/usr/local/bin/uv` (a separate system Python 3.13 install is not required — `uv` manages it cleanly inside `/opt/seiyuu-faceid/.python`).

### 1. Prepare OS Dependencies, User & Repository

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates openssl libgl1 libglib2.0-0 libgomp1

sudo useradd --system --user-group --home-dir /opt/seiyuu-faceid \
  --no-create-home --shell /usr/sbin/nologin faceid

sudo git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git /opt/seiyuu-faceid
cd /opt/seiyuu-faceid
```

*(If the `faceid` user or `/opt/seiyuu-faceid` already exists, skip creating them and update your checkout.)*

### 2. Fetch or Place Model Weights

Download and verify the pinned release bundle directly (requires Python 3.11+):

```bash
sudo python3 tools/fetch_models.py
```

Or copy your authorized model files manually into this exact layout (keep `MODEL_CARD.md` and `ADAFACE_LICENSE`; do **not** copy training photos, features, or local keys; see [Model File List](DEPLOY_LINUX.md#2-生成模型和部署配置包)):

```text
/opt/seiyuu-faceid/models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz
    ├── manifest.json
    ├── MODEL_CARD.md
    └── ADAFACE_LICENSE
```

### 3. Install Locked API Dependencies

```bash
sudo env UV_PYTHON_INSTALL_DIR=/opt/seiyuu-faceid/.python \
  UV_CACHE_DIR=/opt/seiyuu-faceid/.uv-cache \
  UV_LINK_MODE=copy \
  UV_MANAGED_PYTHON=1 \
  UV_PYTHON_DOWNLOADS=automatic \
  /usr/local/bin/uv sync --locked --no-dev --extra api --python 3.13

sudo chown -R faceid:faceid /opt/seiyuu-faceid

# Smoke-test imports as the service user
sudo -u faceid /opt/seiyuu-faceid/.venv/bin/python -c \
  'import cv2, numpy, onnxruntime; from seiyuu_faceid.api.app import create_app'
```

> [!NOTE]
> Storing managed Python in `/opt/seiyuu-faceid/.python` and using `UV_LINK_MODE=copy` keeps `.venv` self-contained so the `faceid` user never needs access to `/root`. At runtime, `systemd` launches `.venv` directly without invoking `uv` or downloading anything. See the [uv environment reference](https://docs.astral.sh/uv/reference/environment/).

---

<a id="启动服务"></a>

## Step 2: Configure & Start the systemd Service

### 1. Create the Root-Owned Environment File

```bash
sudo install -m 0600 deploy/faceid-native.env.example /etc/seiyuu-faceid.env
sudoedit /etc/seiyuu-faceid.env
```

Generate a random key with `openssl rand -hex 32` and set `SEIYUU_FACEID_API_KEY=<your-key>` inside `/etc/seiyuu-faceid.env`.

> [!WARNING]
> Leaving `SEIYUU_FACEID_API_KEY` empty disables API authentication. Keep `/etc/seiyuu-faceid.env` owned by `root:root` (`0600`) — `systemd` reads it before dropping privileges, so the `faceid` user does not need read access.

### 2. Install & Enable the Unit

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/seiyuu-faceid.service
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

# Verify status and readiness
sudo systemctl status seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
# Expected: {"status":"ready"}
```

By default, the service listens on **`127.0.0.1:8000`** with 1 worker, a 60-second graceful shutdown window, and a 90-second systemd stop timeout. For remote access, expose it behind an HTTPS reverse proxy while keeping Bearer API key authentication enabled. See [API Reference](API.md).

### Day-2 Operations

| Action | Command |
| --- | --- |
| Tail live logs | `sudo journalctl -u seiyuu-faceid.service -f` |
| Apply config or `/etc/seiyuu-faceid.env` changes | `sudo systemctl restart seiyuu-faceid.service` |
| Upgrade code & deps | Stop service → `git pull` → re-run `uv sync` + `chown` → `sudo systemctl start seiyuu-faceid.service` |

---

<a id="在同一主机比较资源"></a>

## Step 3: Benchmark on the Same Host (Optional)

Stop the API service first so two model copies do not compete for CPU and RAM:

```bash
sudo systemctl stop seiyuu-faceid.service
cd /opt/seiyuu-faceid

sudo -u faceid env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python tools/benchmark_target.py --config configs/n150.yaml \
  --synthetic --samples 8 --runs 5 --warmups 2 --repeats 2 \
  --output /tmp/n150-native-benchmark.json > /tmp/n150-native-stdout.json

sudo systemctl start seiyuu-faceid.service
```

> [!NOTE]
> - `benchmark_target.py` refuses to overwrite existing output files — pick fresh `/tmp/*.json` names for each run.
> - Synthetic crops measure aligned-face feature extraction and classification only (no API key or training data required; excludes detection and HTTP overhead).
> - When comparing bare-metal vs. Docker on the same host, run them sequentially with identical models, configs, Python/ORT versions, and thread env vars. Do not subtract container memory from process RSS (different accounting scopes), and do not extrapolate Linux/N150 performance from macOS numbers.
