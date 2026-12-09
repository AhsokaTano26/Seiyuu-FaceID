# Native Runtime Architecture Design (C++17 + Go)

[English](DESIGN.md) | [简体中文](DESIGN.zh-CN.md) | [日本語](DESIGN.ja.md)

Design specification for the single-process native runtime targeting **Intel N150 / 8 GB Linux** (with Python retained as the reference implementation). One Go HTTP process calls a C++17 shared library in-process via `cgo` — hosting 3 persistent ONNX Runtime CPU sessions (SCRFD, AdaFace IR101, R50) with serialized HTTP inference and parallel dual-backbone execution. The FTZ/DAZ build passed target-machine parity and performance checks and entered production on N150 on 2026-10-28.

## 1. Interface & Export Schema (`native-model.json`, v1)

- **C ABI (`include/faceid.h`)**: Owns memory lifecycle and error conversion (`faceid_create`, `faceid_destroy`, `faceid_process_encoded`, `faceid_process_bgr`, `faceid_model`, `faceid_free`). Go validates all SHA-256 digests before creating the engine; C++ validates dimensions, finite parameters, and performs all CV/inference/scoring.
- **Offline export (`tools/export_native_model.py`)**: Converts `classifier.npz` losslessly into `models/selected/native-model.json` without modifying ONNX weights:
  - `model_id`, `source_assets`, `detector_sha256`, relative `models` paths (`detector`, `adaface`, `r50`), ordered `class_names`.
  - `head`: float64 `mean`/`scale`, float32 `coefficients`/`intercept`.
  - `runtime`: `intra_op_threads`, `detector_intra_op_threads`, `inter_op_threads`, `parallel_backbones`, `allow_spinning`, `enable_cpu_mem_arena`, optional strict-bool `flush_denormals` (default `false`; Linux `x86_64` only, RAII MXCSR save/restore + ORT worker pool config).
  - `detector`, `quality`, `recognition` sections matching YAML defaults.
- **Identifiers**: `model_id` matches Python; Go sets HTTP `recognition_id` to `SHA256("native-v1\n" + raw_json_bytes)` so any config or detector change alters it.

## 2. HTTP Scope & Validation Requirements

- **Routes**: `/health`, `/ready`, `/v1/model`, `/api/v1/detect`, `/v1/detect`, `/v1/recognize`, `/v1/recognize/batch` (no UI or Swagger).
- **Limits**: Multipart static JPEG/PNG/WebP (EXIF-applied, animation/APNG rejected), `10 MiB`/file, `81 MiB`/request, `20M` pixels/image, `8` images/batch, `8` in-flight slots, `1` concurrent native inference, queue cancellation, graceful shutdown.
- **Validation**: Verify corrupted assets, malformed uploads, auth, concurrency, shutdown ownership, 1,051-crop + original-image parity, and separate-process benchmarks on target hardware.

## 3. Module Split

1. **Core (`native/src/`, `native/include/`)**: C++ pipeline, C ABI, CMake library, unit & guard CTest suites.
2. **HTTP (`native/go/`)**: Go `net/http` server, `cgo` adapter, API behavior tests, `faceid-bench`.
3. **Integration (`native/build.sh`, `tools/`)**: Pinned SDK builds, model exporter, Python/native parity, and Linux systemd deployment.
