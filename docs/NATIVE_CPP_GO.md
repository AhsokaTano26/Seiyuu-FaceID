# C++ Inference Core + Go HTTP Deployment Guide

[English](NATIVE_CPP_GO.md) | [简体中文](NATIVE_CPP_GO.zh-CN.md) | [日本語](NATIVE_CPP_GO.ja.md)

A zero-Python production runtime that embeds the C++17 inference engine directly inside a single Go HTTP server via `cgo`. It runs the exact same FP32 models (SCRFD, AdaFace IR101, InsightFace R50) and `0.95` acceptance threshold, with optional **FTZ/DAZ subnormal flushing** (`--flush-denormals`) for low-power Linux x86_64 CPUs such as **Intel N150**.

> [!NOTE]
> - **Deliverables**: `bin/faceid-server` + adjacent `lib/` shared libraries + model directory (not a single static binary).
> - **Serving requires no Python or Docker**. Python is only used offline to export `native-model.json` and run parity checks.
> - **API Scope**: Serves `/health`, `/ready`, `/v1/model`, `/api/v1/detect`, `/v1/detect`, `/v1/recognize`, and `/v1/recognize/batch`. Does **not** include `/docs`, `/redoc`, OpenAPI routes, or the upload home page.

---

<a id="build"></a>

## 1. Build from Source

Supported build targets: **Linux `x86_64`** and **macOS `arm64`** (macOS artifacts cannot run on Linux).

**Prerequisites**: C++17 compiler, Make, CMake ≥ 3.20, Go ≥ 1.24, Python ≥ 3.10 (SDK extraction), `curl`, `tar`, and a SHA-256 tool. On Debian/Ubuntu:

```bash
sudo apt-get install -y build-essential cmake curl ca-certificates python3
# Plus Go >= 1.24
```

### Build the Native Runtime

```bash
# Full build: downloads & verifies ONNX Runtime 1.29.0, OpenCV 5.0.0, nlohmann/json 3.12.0,
# compiles C++ core + Go binaries, runs CTest & Go tests, and outputs dist/native-runtime/
bash native/build.sh

# Low-memory hosts (default is 4 jobs):
JOBS=2 bash native/build.sh

# Fast incremental rebuild after C++/Go app changes only (skips OpenCV):
bash native/build.sh --app-only
```

> [!NOTE]
> ONNX Runtime 1.29.0 is fetched from Microsoft's [official NuGet package](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.29.0) with fixed SHA-512 verification (extracted via stdlib Python — no .NET or NuGet CLI required). Other downloads use SHA-256 verification and are cached in `dist/native-deps/downloads/`.

### Export `native-model.json`

Exporting verifies the original ONNX/classifier checksums, converts `classifier.npz` losslessly into JSON, and writes a `.sha256` sidecar. Existing files are never overwritten.

**Standard compatible profile (all supported platforms):**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml
```

**Fast FTZ/DAZ profile (recommended for Intel N150 / Linux x86_64):**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml \
  --flush-denormals --output models/selected/native-n150.json
```

> [!IMPORTANT]
> `--flush-denormals` enables hardware FTZ/DAZ around every C++ inference call (restoring floating-point state on return/exception for Go goroutine safety). It keeps FP32 weights and the `0.95` threshold unchanged, requires Linux `x86_64` with FTZ/DAZ support (macOS ARM explicitly rejects it), and matched all 1,051 holdout crop decisions (`98.48%` Top-1). Re-export JSON whenever you change YAML settings.

Keep this relative model layout:

```text
models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz           # Verified at startup; not read via Python at runtime
    ├── native-model.json
    └── native-model.json.sha256
```

At startup, Go verifies the `.sha256` sidecar, original model hashes, and `model_id`, exiting immediately on mismatch.

---

<a id="startup-and-api"></a>

## 2. Run Locally & Benchmark

```bash
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
dist/native-runtime/bin/faceid-server \
  -model models/selected/native-model.json \
  -addr 127.0.0.1:8000
```

Verify with `curl` or the bundled zero-Python load tool (`faceid-bench`):

```bash
curl --fail http://127.0.0.1:8000/ready
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" -F 'file=@photo.jpg'

# Measure mean / P50 / P95 HTTP latency & server processing time
dist/native-runtime/bin/faceid-bench -url http://127.0.0.1:8000 \
  -image ./photo.jpg -warmups 3 -runs 20
```

### Runtime Limits & Behavior

- **Uploads**: 10 MiB/file, 81 MiB/request, 20M pixels/image, up to 8 images/batch. Static JPEG, PNG, and WebP (EXIF-corrected); all APNGs are rejected. Multipart payloads > 32 KiB spill to temp storage and are deleted when the request finishes.
- **Concurrency & Queueing**: Inference runs serially in-process while up to 8 requests may be parsing, queued, or executing. Excess requests receive `503 server_busy`; cancelled queued requests receive `408 request_cancelled`.
- **Graceful Shutdown**: HTTP shutdown waits up to 90s; active native calls finish before destroying model resources.
- **Contract**: Matches [API.md](API.md) recognition fields (`model_id` matches Python; `recognition_id` encodes the native runtime & config; error wording may differ slightly).

---

<a id="linux-systemd-部署"></a>
<a id="linux-systemd"></a>

## 3. Production Linux systemd Deployment

The hardened unit template [`native/deploy/seiyuu-faceid.service`](../native/deploy/seiyuu-faceid.service) uses `DynamicUser`, a read-only filesystem, and a private `/tmp`, listening on `0.0.0.0:8000` by default.

### 1. Stage Release Directory & API Key

Place models and runtime on the main disk with read/execute permissions (non-writable by the service user):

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
            ├── native-model.json          # e.g. renamed from native-n150.json
            └── native-model.json.sha256   # Regenerate sidecar if renamed!
```

Create `/etc/seiyuu-faceid/api.env` (`root:root`, mode `0600`) containing `SEIYUU_FACEID_API_KEY=<your-key>`. Confirm port `8000` is free.

### 2. Enable & Verify

```bash
sudo install -m 0644 native/deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

curl --fail http://127.0.0.1:8000/ready
sudo systemctl status seiyuu-faceid.service
```

### Rollback to Docker

Disable the systemd service **before** starting the old container to prevent port conflicts:

```bash
sudo systemctl disable --now seiyuu-faceid.service
docker update --restart=unless-stopped <original-container-name>
docker start <original-container-name>
curl --fail http://127.0.0.1:8000/ready
```

---

<a id="parity-validation"></a>

## 4. Parity Validation & Benchmark Summary

Verify numerical and decision parity between Python and C++:

```bash
# Use .so on Linux and .dylib on macOS
uv run --extra api python tools/validate_native.py \
  --library dist/native-runtime/lib/libfaceid_core.so \
  --model models/selected/native-model.json --config configs/n150.yaml \
  --crop-dir /path/to/aligned-112-crops \
  --image-dir /path/to/original-images --encoded --output /tmp/native-parity.json
```

*(Note: C++ NMS breaks exact score ties in reverse index order vs. NumPy's unstable sort; sampled regression checks decision parity rather than universal bitwise equality.)*

<a id="local-regression"></a>
<a id="local-http-resources"></a>
<a id="standard-dataset-retest"></a>

### Key Measured Results

| Environment / Test | Summary |
| --- | --- |
| **macOS ARM64 Parity (1,051 crops + 12 originals)** | 100% Top-1, Top-5, and `0.95` acceptance match (**98.48%**, 1,035/1,051). Max feature diff `2.24e-8`, max prob diff `3.58e-7`. |
| **macOS ARM64 HTTP (12 originals × 4 rounds, 3 processes)** | C++/Go vs Python: mean latency **85.00 ms vs 94.13 ms (-9.7%)**, P95 **103.15 ms vs 113.83 ms (-9.4%)**, peak RSS **1026.94 MiB vs 1160.89 MiB (-11.5%)**. |
| **M4 Pro LFW / WIDER FACE (756 images, 9,072 requests)** | Full recognition mean latency **58.82 / 75.33 ms (-1.83% / -2.67%)**; detection-only **-7.9% / -14.7%**; median peak RSS **-3.8%**. Full accuracy: LFW **99.13%** (6,000 pairs), WIDER Easy/Med/Hard AP **85.49 / 79.48 / 48.84** (×100). See [Performance](STANDARD_DATASET_BENCHMARK.md) & [Accuracy](STANDARD_DATASET_ACCURACY.md). |
| **Intel N150 + 8 GB (Linux x86_64)** | Standard baseline showed no reliable speedup and higher peak RSS; **FTZ/DAZ (`--flush-denormals`)** measured **~0.681 s/req** with **98.48%** Top-1 unchanged and took over production on 2026-10-28 (long-run & stress tests pending). See [N150 Report](N150_BENCHMARK.md). |

For deep architectural details, see [Technical Architecture](TECHNICAL_ARCHITECTURE.md) and [Native Design](../native/DESIGN.md).
