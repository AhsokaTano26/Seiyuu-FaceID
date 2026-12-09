<div align="center">

# Seiyuu FaceID

**Fast, local-first CPU face detection and supervised identity recognition — zero cloud dependencies.**

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

[![CI](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml/badge.svg)](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/docker/v/tano26/seiyuu-faceid?label=Docker%20Hub&sort=semver)](https://hub.docker.com/r/tano26/seiyuu-faceid)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.29.0-005CED)](models/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Quick Start](#-quick-start) · [How It Works](#-how-it-works) · [Benchmarks](#-model-versions--benchmarks) · [HTTP API](#-http-api) · [Deployment](#-deployment-options) · [Docs](docs/README.md)

</div>

---

**Seiyuu FaceID** is a self-hosted face detection and identity classification system powered by **SCRFD + AdaFace IR101 + InsightFace R50 + StandardScaler + Logistic Regression**. Everything runs locally on CPU via ONNX Runtime — no GPU, no PyTorch at inference time, and no external API calls.

## ✨ Highlights

- **100% Local & Offline-Capable**: Detection, 5-point alignment, dual-backbone feature extraction, and classification all run on your own CPU.
- **High-Accuracy Dual-Backbone Fusion**: Combines frozen **AdaFace IR101** and **InsightFace R50** embeddings (`98.48%` Top-1 on the 50-identity holdout; `99.38%` Top-1 on the 606-identity release; `99.13%` on LFW).
- **Production-Ready HTTP API**: FastAPI (Python) and native **C++ / Go** runtimes with Bearer auth, upload validation, batch inference, `/docs` OpenAPI UI, and same-host fast face detection (`/api/v1/detect`).
- **Built-in Web UI & CLI**: Manage raw photos, perform human face review, and run single or batch recognition locally with Streamlit or CLI tools.
- **Flexible Deployment**: Ship with **Docker Compose** (`linux/amd64` & `linux/arm64`), **Python + systemd**, or **C++/Go + systemd** — including tuned presets for low-power hosts like **Intel N150 (6W, 8 GB)**.

---

## 🚀 Quick Start

> [!NOTE]
> Model weights (~416 MiB) are excluded from Git. Run `python3 tools/fetch_models.py` once to download and SHA-256-verify the pinned model bundle from GitHub Releases (requires Python 3.11+).

### Option 1: Run Locally with Python (Web UI, CLI & API)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
# 1. Clone and install dependencies
git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git
cd Seiyuu-FaceID
uv sync --locked --extra api --extra web --extra dev

# 2. Download and verify the model bundle into models/
python3 tools/fetch_models.py

# 3. Choose how you want to run:
uv run streamlit run app.py                                                       # Web UI (review & recognize)
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000  # HTTP API + /docs
uv run python tools/recognize.py path/to/photo.jpg                                # CLI single image
uv run python tools/batch_recognize.py path/to/photos                             # CLI folder batch
```

Once the API is running, open `http://127.0.0.1:8000` for the built-in upload test page or `http://127.0.0.1:8000/docs` for interactive Swagger docs.

### Option 2: Run with Docker Compose (Recommended for Servers)

Requires Docker Engine and Docker Compose v2.

```bash
# 1. Fetch models and create your environment file
python3 tools/fetch_models.py
cp deploy/.env.example .env && chmod 600 .env

# 2. Generate a random API key and write it into .env
sed -i.bak "s/^SEIYUU_FACEID_API_KEY=.*/SEIYUU_FACEID_API_KEY=$(openssl rand -hex 32)/" .env && rm -f .env.bak

# 3. Pull the image, start the service, and verify readiness
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# -> {"status":"ready"}
```

For offline/air-gapped servers, Intel N150 tuning, or systemd without Docker, see [Deployment Options](#-deployment-options).

---

## 🧠 How It Works

```mermaid
flowchart LR
    A["Input Image\n(JPEG / PNG / WebP)"] --> B["SCRFD Detector\n(det_500m.onnx)"]
    B --> C["Quality Gate\n(size ≥ 48px, sharpness ≥ 20)"]
    C -->|Pass| D["5-Point Alignment\n(112×112)"]
    C -->|Fail| R1["status: review\n(quality_rejected)"]
    D --> E1["AdaFace IR101\n(512-D unit)"]
    D --> E2["InsightFace R50\n(512-D unit)"]
    E1 --> F["Concat & ÷ √2\n(1024-D)"]
    E2 --> F
    F --> G["StandardScaler +\nLogistic Regression"]
    G -->|"p ≥ 0.95"| H["status: recognized\n(identity + top-k)"]
    G -->|"p < 0.95"| R2["status: review\n(low_probability + top-k)"]
```

1. **Detection & Quality Gate**: SCRFD locates faces and 5 facial landmarks. Faces that are too small or too blurry are marked `review` (`quality_rejected`).
2. **Parallel Dual Backbones**: Each aligned `112×112` face is encoded in parallel by frozen **AdaFace IR101** and **InsightFace R50** (`runtime.parallel_backbones: true`, 2 intra-op threads per backbone by default).
3. **Fusion & Classification**: Unit embeddings are concatenated in `(AdaFace, R50)` order, divided by `√2`, standardized, and scored by a multinomial logistic regression head.
4. **Thresholding**: Scores are class probabilities over the model's built-in identities. By default, predictions with `probability ≥ 0.95` return `recognized`; lower scores return `review` with ranked `candidates`.

> [!IMPORTANT]
> Class probabilities are closed-set probabilities over the trained identities. Open-set rejection of unknown people or character artwork has not been calibrated and requires separate validation.

---

## 📊 Model Versions & Benchmarks

### Trained Identity Bundles

| Model Bundle | Identities | Fit Faces | Holdout Faces | Top-1 Accuracy | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Default local (`models/selected/` & CI pin) | 50 | 4,064 | 1,051 | **98.48%** (1,035/1,051) | Top-5: `99.14%`, Macro-F1: `99.10%` (49 classes with test samples). Selected after repeated comparisons on historical holdout. |
| Published [`models-5cc19e9d5b1a30aa`](docs/MODEL_ACCURACY_20261103.md) | 606 | 49,858 | 8,759 | **99.38%** (8,705/8,759) | Folder-derived labels (not individually hand-verified). Separate dataset & report. |

Always verify the active model via `GET /v1/model` and the classifier SHA-256 checksum. See the [606-identity report](docs/MODEL_ACCURACY_20261103.md) and [50-identity optimization report](docs/CLASSIFIER_OPTIMIZATION.md) for full details and caveats.

### Standard Datasets & Hardware Performance

| Benchmark | Scope | Result | Report |
| --- | --- | --- | --- |
| **LFW Verification** | All 6,000 pairs (10-fold, fused embeddings) | **99.13%** accuracy | [Standard Accuracy](docs/STANDARD_DATASET_ACCURACY.md) |
| **WIDER FACE Detection** | All 3,226 validation images (SCRFD) | Easy **85.49** / Medium **79.48** / Hard **48.84** AP (×100) | [Standard Accuracy](docs/STANDARD_DATASET_ACCURACY.md) |
| **M4 Pro Runtime (Python vs C++/Go)** | 756 fixed LFW/WIDER images, 9,072 timed HTTP requests | C++/Go **1.8%–2.7%** lower full-recognition latency | [Standard Benchmark](docs/STANDARD_DATASET_BENCHMARK.md) |
| **Intel N150 + 8 GB (Linux)** | 4C/4T 6W host — Python preset & C++/Go FTZ/DAZ | Python N150 preset: **-34.4%** CPU time (+37.9% latency). Native FTZ/DAZ: **~0.68 s/req**, Top-1 unchanged at **98.48%** | [N150 Benchmark](docs/N150_BENCHMARK.md) |

---

## 🔌 HTTP API

| Method | Endpoint | Auth | Purpose |
| --- | --- | :---: | --- |
| `GET` | `/health`, `/ready` | No | Process liveness and model readiness probes |
| `GET` | `/v1/model` | Yes | Loaded model ID, identity list, defaults, and upload limits |
| `POST` | `/api/v1/detect` | Yes + Local/CIDR | Fast same-host face-presence check (`has_face`, `face_count`, `faces`) |
| `POST` | `/v1/detect` | Yes | Bounding boxes, detector scores, and 5 facial landmarks |
| `POST` | `/v1/recognize` | Yes | Single-image face detection and identity recognition |
| `POST` | `/v1/recognize/batch` | Yes | Ordered batch recognition (up to 8 images per request) |

```bash
# Single-image recognition
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

# Fast same-host face-presence detection (default: 20M px max, 5s timeout)
curl --fail-with-body 'http://127.0.0.1:8000/api/v1/detect?score_threshold=0.7' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

- **Auth**: Set `SEIYUU_FACEID_API_KEY` to require `Authorization: Bearer <key>` on `/v1/*` and `/api/v1/detect`.
- **Docs & Schema**: Full contract in [API Guide](docs/API.md), importable OpenAPI spec at [detect.openapi.yaml](docs/detect.openapi.yaml), and live Swagger UI at `/docs` (Python runtime).

---

## 🚢 Deployment Options

| Method | Best For | Runtime | Includes `/docs` UI | Guide |
| --- | --- | --- | :---: | --- |
| **Docker Compose** | Fastest standard Linux server setup (`amd64` / `arm64`, online or air-gapped) | Python + FastAPI + ORT | Yes | [Docker & Offline Guide](docs/DEPLOY_LINUX.md) |
| **Python + systemd** | Bare-metal Debian/Ubuntu without Docker | Python + uv + systemd | Yes | [Python/systemd Guide](docs/DEPLOY_NATIVE_LINUX.md) |
| **C++ / Go + systemd** | Low-power x86_64 hosts (e.g., Intel N150 with `--flush-denormals`) or zero-Python serving | Native C++17 + Go + systemd | No | [C++/Go Native Guide](docs/NATIVE_CPP_GO.md) |
| **Intel N150 Preset** | Tuning CPU/memory tradeoffs on 4-core 6W hosts | `configs/n150.yaml` / `compose.n150.yaml` | Depends on runtime | [Intel N150 Guide](docs/N150.md) |

- **Docker Images**: Published to [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid) (`linux/amd64`, `linux/arm64`).
- **Pre-packaged CI Bundles**: Available in GitHub Actions Artifacts (`docker`, `python`, `native-linux-amd64`).
- **Model Releases**: Verified model archives with training sample counts are published in [GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases).

### 🤖 Deploy with an AI Agent

Copy and paste this prompt into your coding agent (Antigravity, Claude Code, Codex, Cursor, etc.):

```text
Deploy Seiyuu-FaceID on this machine using the repository docs (docs/DEPLOY_LINUX.md, docs/DEPLOY_NATIVE_LINUX.md, docs/NATIVE_CPP_GO.md, docs/N150.md).
1. Inspect OS, CPU arch (uname -m), RAM, and whether Docker/Compose or systemd is available; pick the best mode (Docker Compose by default, or Intel N150 / native C++/Go if on a low-power x86_64 host).
2. Download and SHA-256-verify models via `python3 tools/fetch_models.py`, generate a random `SEIYUU_FACEID_API_KEY` (`openssl rand -hex 32`) in `.env` (chmod 600, never commit or echo the secret), and start the service.
3. Verify `/ready` returns 200, authenticated `/v1/model` succeeds, unauthenticated `/v1/recognize` returns 401, and report the listening address and service status.
```

---

## 🛠️ Training, Evaluation & Development

The historical 50-identity dataset contains 5,115 face records split into `3,574 / 490 / 1,051` (train / val / test), with the final head fitted on `4,064` rows. Unclassified photos remain unlabeled and character artwork is excluded from real-person training labels.

```bash
# Reproduce the classifier head (writes to a new path; does not overwrite models/selected/)
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# Evaluate using frozen features or re-extracted crops
uv run python tools/evaluate.py
uv run python tools/evaluate.py --reextract

# Run tests and linter
uv run pytest
uv run ruff check .
```

See the [Data Layout Guide](data/README.md) and [Training Guide](training/README.md) for dataset structure, head search, and adding new identities.

---

## 📚 Documentation

| Topic | Document |
| --- | --- |
| Full Documentation Index | [docs/README.md](docs/README.md) |
| HTTP API Reference | [docs/API.md](docs/API.md) · [detect.openapi.yaml](docs/detect.openapi.yaml) |
| Technical Architecture | [docs/TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md) |
| Deployment Guides | [Docker / Offline](docs/DEPLOY_LINUX.md) · [Python/systemd](docs/DEPLOY_NATIVE_LINUX.md) · [C++/Go Native](docs/NATIVE_CPP_GO.md) · [Intel N150](docs/N150.md) · [CI/CD](docs/CI_CD.md) |
| Models, Data & Training | [Models](models/README.md) · [Data Layout](data/README.md) · [Training](training/README.md) |
| Evaluation & Benchmarks | [606-Identity Report](docs/MODEL_ACCURACY_20261103.md) · [50-Identity Search](docs/CLASSIFIER_OPTIMIZATION.md) · [N150 Benchmark](docs/N150_BENCHMARK.md) · [LFW/WIDER Performance](docs/STANDARD_DATASET_BENCHMARK.md) · [LFW/WIDER Accuracy](docs/STANDARD_DATASET_ACCURACY.md) |

---

## 📄 License & Upstream Model Terms

- **Project Code**: Released under the [MIT License](LICENSE).
- **Pretrained Model Weights**: Excluded from Git and governed by their upstream licenses — **AdaFace** is MIT-licensed (`models/selected/ADAFACE_LICENSE`), while **InsightFace** pretrained weights (`det_500m.onnx`, `w600k_r50.onnx`) are restricted to **non-commercial research** under upstream InsightFace terms. See [Model Sources & Terms](models/README.md).
