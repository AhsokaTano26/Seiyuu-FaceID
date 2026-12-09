# Intel N150 Hardware Benchmark & FTZ/DAZ Validation Report

[English](N150_BENCHMARK.md) | [简体中文](N150_BENCHMARK.zh-CN.md) | [日本語](N150_BENCHMARK.ja.md)

**Validation Dates**: 2026-10-27 (baselines & FTZ/DAZ experiments) · 2026-10-28 (production cutover)

## TL;DR

On a 4-core / 4-thread, 6 W **Intel N150 + 8 GB** Linux host, switching from Python to C++/Go alone did **not** speed up inference (`11.415 s` vs `11.401 s`). Root-cause diagnosis traced the bottleneck to **FP32 subnormal (denormal) number stalls** inside AdaFace IR101 (`202,104` subnormals) and R50 (`30,184` subnormals). Enabling **hardware FTZ/DAZ** (`--flush-denormals`) around ORT calls cut mean HTTP latency to **680.8 ms/request** (~12–17× faster than earlier phases) with **0 decision regressions** on all 1,051 holdout crops (**98.48%** Top-1) and 12 original images.

| Configuration | Mean HTTP | HTTP P95 | Timed CPU / Req | Peak RSS | Holdout Top-1 |
| --- | ---: | ---: | ---: | ---: | :---: |
| `python_original` (2T/backbone, seq, spin ON) | 8.277 s | 21.000 s | 20.937 s | **751.27 MiB** | 98.48% |
| `python_n150` (1T/backbone, par, spin OFF) | 11.415 s | 29.207 s | 13.731 s (-34.4%) | 758.95 MiB | 98.48% |
| `native_n150` (C++/Go, matching N150 profile) | 11.401 s | 29.165 s | 13.710 s | 906.97 MiB | 98.48% |
| **Native FTZ/DAZ (`--flush-denormals`, later phase)** | **0.681 s** | **1.607 s** | **1.032 s** | 885.84 MiB | **98.48%** |

> [!IMPORTANT]
> The FTZ/DAZ candidate was measured in a separate phase after the three-way baseline (not an interleaved A/B run), and peak RSS remains ~17.9% higher than `python_original`. The 12-image workload includes one 3-face photo, which drives P95. Long-run and stress acceptance tests remain pending.

---

## 1. Test Environment & Fixed Inputs

| Component | Details |
| --- | --- |
| **Hardware** | Intel N150 (4 logical CPUs, `powersave` governor snapshot), 8 GB RAM (~7.535 GiB visible), main SSD |
| **OS & Libs** | Linux `x86_64`, kernel `6.8.0-142-generic`, glibc `2.39`, ONNX Runtime `1.29.0`, OpenCV `5.0.0` |
| **Python Ref** | Python `3.12.3`, NumPy `2.5.2`, `opencv-python 5.0.0.93`, Pillow `12.3.0` |
| **Build Checks** | `$ORIGIN/../lib` rpath loading verified; 2 C++ CTest, Go unit/native/HTTP tests, and 20 Python export/validation tests passed on N150 |
| **Fixed Inputs** | **1,051** historical holdout crops (full parity) + **12** holdout-source originals containing **14** faces (11 single-face + 1 three-face; end-to-end & HTTP timing) |
| **Shared Config** | `max_long_edge: 1920`, SCRFD `640×640`, detect/NMS `0.50/0.40`, min face `48 px`, sharpness `20.0`, `top_k: 5`, threshold `0.95`, detector `2` threads, inter-op `1`, CPU arena ON |

*(Note: Background production containers stayed running with load logged; cgroup CPU quota throttling was 0. Mac HTTP benchmarks used a different 12-image set and cannot be divided by N150 times to compute a hardware speed ratio.)*

---

<a id="accuracy-and-parity"></a>

## 2. Accuracy & Parity (`python_n150` vs. `native_n150`)

Python and C++ ran in separate workers to avoid shared-library cross-talk:

- **1,051 Holdout Crops**: Both achieved **1,035 / 1,051 = 98.48%** Top-1, **99.14%** Top-5, **99.10%** Macro-F1 (49 supported classes), `1,011` accepted (`4` wrong), `40` review. **0 added / 0 corrected errors**; 100% Top-1, ordered Top-5, and `0.95` decision parity. Max abs feature diff `2.24e-8`, max prob diff `4.77e-7`.
- **12 Originals / 14 Faces** (predecoded BGR + native direct decode): 100% match on face counts, boxes, detector/quality scores, candidate order, and decisions; max prob diff `2.38e-7`.

---

## 3. Three-Way HTTP Baseline (432 Timed Requests)

Each of the 3 groups ran **3 fresh processes × (12 warmup + 48 timed requests)** in rotated order (`9` processes, `432` timed requests total). Table values are medians of the 3 process-level metrics (nearest-rank P50/P95 per process). All 9 pairwise output-parity checks passed.

| Metric (Median of 3 Processes) | `python_original` | `python_n150` | `native_n150` |
| --- | ---: | ---: | ---: |
| Mean HTTP Time (s/req) | 8.277 | 11.415 (+37.9%) | 11.401 (-0.12% vs `python_n150`) |
| HTTP P50 / P95 (s/req) | 7.119 / 21.000 | 9.797 / 29.207 | 9.780 / 29.165 |
| Mean Server Processing (s/req) | 8.252 | 11.393 | 11.380 |
| Timed CPU Time (CPU s/req) | 20.937 | 13.731 (-34.4%) | 13.710 |
| Mean Occupied Cores | 2.529 | 1.203 | 1.203 |
| Process Peak RSS (MiB) | 751.27 | 758.95 (+1.0%) | 906.97 (+19.5% vs `python_n150`) |

**Takeaway**: `python_n150` traded **34.4% less CPU time** for **37.9% longer wait time**. Rewriting in C++/Go with identical settings showed **no reliable speedup** (`-0.12%`, within run-to-run noise) and **+19.5% higher peak RSS**.

---

<a id="ftz-daz-follow-up"></a>

## 4. Independent FTZ/DAZ Investigation & Results

### Why Subnormals Stalled the N150

A read-only audit of top-level FP32 ONNX initializers (`0 < |x| < 2^-126`) found:

| Model | Subnormal FP32 Values | Tensors Containing Subnormals |
| --- | ---: | ---: |
| AdaFace IR101 | **202,104** | 24 |
| InsightFace R50 | **30,184** | 25 |

### Controlled 3-Crop Kernel Diagnosis (Sequential, 1 Thread, Spin OFF)

| Scope (Median of 9 Runs) | FTZ/DAZ OFF | FTZ/DAZ ON | Ratio |
| --- | ---: | ---: | ---: |
| AdaFace IR101 | 9.615 s/crop | **0.470 s/crop** | **20.45×** |
| InsightFace R50 | 1.858 s/crop | **0.251 s/crop** | **7.41×** |
| Both Backbones Sequentially | 11.471 s/crop | **0.721 s/crop** | **15.92×** |

### Safe Thread-State Guard (`denormal_guard.hpp`)

Because Go goroutines migrate across OS threads, relying on one-time session setup is unsafe. The C++ core saves the calling thread's full `MXCSR` on entry to every ORT session creation and `Model::run`, sets FTZ/DAZ (plus ORT's `session.set_denormal_as_zero` for worker pools), and restores `MXCSR` via RAII on return or exception. Preprocessing and the classification head remain outside the guard, and `fast-math` is disabled. Supported only on **Linux `x86_64`** (explicitly rejected on macOS ARM).

### Full Regression & HTTP Benchmark (FTZ/DAZ Candidate)

- **1,051 Crops + 12 Originals vs. Frozen Python (FTZ OFF)**: **1,035 / 1,051 = 98.48%** Top-1, **0 added / 0 corrected errors**, 100% Top-1 / Top-5 / `0.95` parity (`1,011` accepted, `4` wrong, `40` review). Max feature diff `2.24e-8`, max prob diff `4.77e-7` (crops) and `2.38e-7` (originals).
- **3 Fresh HTTP Processes (144 Timed Requests, verified library inode in `/proc/<pid>/maps`)**:
  - Mean HTTP: **680.785 ms/req** (process range `676.9–683.2 ms`) — **-91.8%** vs. `python_original` (`12.16×`), **-94.0%** vs. `native_n150` (`16.75×`).
  - HTTP P50 / P95: **591.256 ms** / **1,607.468 ms** · Server processing: **659.466 ms**.
  - Timed CPU: **1,032.083 CPU ms/req** (**1.516** avg cores) · Peak RSS: **885.836 MiB** (+17.9% vs. `python_original`, -2.3% vs. `native_n150`).
  - All 144 HTTP responses matched the frozen Python reference.

---

## 5. Production Cutover (2026-10-28) & Evidence

The audited patch was integrated into `native/` (enabled via `tools/export_native_model.py --flush-denormals`; off by default) and deployed as `/opt/seiyuu-faceid/releases/20261028-ftz/` (`seiyuu-faceid.service`) on port `8000`, keeping the old Docker container stopped for instant rollback.

| Deployed Artifact | SHA-256 |
| --- | --- |
| C++ Core Library | `9bdc3f7728c4dc7aa79002c3bb2d4cf0e6cc22aef2ab54d87a5310159849e158` |
| Go Server Binary | `cfc2163b46a2143ac0a393e370ae86e7487415149867eec2a7ac78998babeafe` |
| FTZ Model JSON | `cb9c53d87f733f182168f2c3ef1465fa05828f43f8382e3f38698e9baad07190` |

- **Post-cutover smoke test (12 originals / 14 faces)**: 100% output parity (`max prob diff 2.38e-7`), mean **655.36 ms** (including first request), peak RSS **806.81 MiB**, auth/readiness verified, 9 other containers untouched, ~60.11 GiB free disk.
- **Local ignored evidence**: `data/experiments/n150-remote-20261027/` and `data/experiments/n150-deploy-20261028/deployment.json`.
- **Related guides**: [C++/Go Native Deployment](NATIVE_CPP_GO.md) · [Technical Architecture](TECHNICAL_ARCHITECTURE.md) · [Intel FTZ/DAZ Docs](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-1/set-the-ftz-and-daz-flags.html) · [ORT Config Keys](https://github.com/microsoft/onnxruntime/blob/v1.29.0/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h).
