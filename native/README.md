# Native C++17 + Go Runtime

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

A zero-Python production runtime for the existing FP32 ONNX models. A single Go process invokes the C++17 inference library in-process via `cgo`:

- **C++17 (`native/src/`)**: Image decoding, SCRFD detection, 5-point alignment, parallel AdaFace IR101 + R50 inference, and classification.
- **Go (`native/go/`)**: HTTP server, Bearer auth, multipart upload validation, request queueing, and `faceid-bench` load tool.
- **Python**: Used only offline for exporting `native-model.json` and running parity checks — never required while serving.

## Quick Links

- **Build, Export & Deploy**: [C++ / Go Native Guide](../docs/NATIVE_CPP_GO.md)
- **Linux systemd Rollout & Rollback**: [systemd Deployment](../docs/NATIVE_CPP_GO.md#linux-systemd) · [`deploy/seiyuu-faceid.service`](deploy/seiyuu-faceid.service)
- **Internal Architecture**: [Native Runtime Design](DESIGN.md) · [Technical Architecture](../docs/TECHNICAL_ARCHITECTURE.md)
- **Hardware Results**: [Intel N150 Benchmark Report](../docs/N150_BENCHMARK.md)

## Status Summary (Intel N150 & macOS)

| Experiment | Summary |
| --- | --- |
| **Standard FP32 Baseline (N150)** | Passed Linux build, startup, 1,051-crop & 12-original parity, and three-way HTTP baseline. Under matching thread settings, standard native mode showed no reliable speedup over Python and higher peak RSS. |
| **FTZ/DAZ Fast Path (N150)** | Integrated into `native/` via `--flush-denormals` at export (Linux x86_64 only; disabled by default; rejected on macOS ARM). Measured **~680.8 ms/req** median mean latency with **98.48%** holdout Top-1 unchanged. Replaced the N150 API service on 2026-10-28; long-run and stress acceptance remain pending. |
| **API Scope** | Serves `/health`, `/ready`, `/v1/model`, `/api/v1/detect`, `/v1/detect`, `/v1/recognize`, `/v1/recognize/batch`. Does **not** serve `/docs`, `/redoc`, or the upload UI. |
