# Standard-Dataset Runtime Benchmark (LFW & WIDER FACE on M4 Pro)

[English](STANDARD_DATASET_BENCHMARK.md) | [简体中文](STANDARD_DATASET_BENCHMARK.zh-CN.md) | [日本語](STANDARD_DATASET_BENCHMARK.ja.md)

**Benchmark Date**: 2026-10-28 · **Platform**: Apple M4 Pro (14 logical CPUs) / 24 GiB, macOS 26.6.2 ARM64 (FTZ/DAZ off)

## TL;DR

Across **756 fixed public-dataset images**, **6 fresh service processes**, and **9,072 timed HTTP requests**, switching from Python to C++/Go under identical `configs/n150.yaml` thread settings reduced full-recognition mean HTTP latency by only **1.8%–2.7%** and median peak RSS by **3.8%**, while detection-only latency improved by **7.9%–14.7%**. Full recognition remains dominated by ONNX Runtime dual-backbone computation.

> [!NOTE]
> This report measures **runtime speed, memory, and output parity** on macOS ARM (FTZ/DAZ disabled). For full 6,000-pair LFW accuracy and WIDER AP, see [Standard-Dataset Accuracy](STANDARD_DATASET_ACCURACY.md). For Intel N150 x86_64 + FTZ/DAZ results, see [N150 Hardware Benchmark](N150_BENCHMARK.md).

---

## 1. Fixed Inputs & Protocol

- **Sampling**: Deterministic seed `20261028-standard-benchmark-v1` (sorted by `SHA256(seed + ':' + path/identity)`), never filtered by model output, no re-encoding.
  - **LFW** (original non-funneled, [mirror](https://huggingface.co/datasets/DerrickUnleashed/LFW/tree/f7571fa9dd5a5c31ab781de5227c6f1b6171c0c5)): **512 images** (1 per identity, `250×250` JPEG; `lfw.tgz` SHA-256 `055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0`).
  - **WIDER FACE val** ([mirror](https://huggingface.co/datasets/CUHK-CSE/wider_face/tree/833d07e7bf3860f294242312fe95eed0561eeb17/data)): **244 images** (4 per each of 61 scenes, `1024 px` wide × `351–2014 px` tall; `WIDER_val.zip` SHA-256 `f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a`, `wider_face_split.zip` `c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c`).
- **Execution**: 3 fresh processes per runtime (`Python → native → native → Python → Python → native`), sequential single-client loopback requests, 10 untimed warmups per phase (**240 warmup + 9,072 timed requests**). Metrics below are **medians of the 3 process-level metrics** (nearest-rank P50/P95).
- **Stack**: Python `3.13.15`, NumPy `2.5.2`, ORT `1.29.0`, OpenCV `5.0.0.93`, Pillow `12.3.0`, FastAPI `0.154.0`, Uvicorn `0.54.0` vs. Go `1.26.2`, C++17, OpenCV `5.0.0`, ORT `1.29.0`.

---

## 2. Full Recognition (`/v1/recognize`)

| Dataset | Runtime | Mean HTTP | P50 | P95 | Sequential Throughput | CPU / Req |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LFW (512 imgs) | Python | 59.91 ms | 54.46 ms | 93.99 ms | 16.69 img/s | 100.98 ms |
| LFW (512 imgs) | C++/Go | **58.82 ms (-1.83%)** | 53.13 ms | 92.11 ms | 17.00 img/s | 100.57 ms |
| WIDER (244 imgs) | Python | 77.39 ms | 58.87 ms | 212.00 ms | 12.92 img/s | 130.35 ms |
| WIDER (244 imgs) | C++/Go | **75.33 ms (-2.67%)** | 55.87 ms | 210.70 ms | 13.27 img/s | 128.87 ms |

Workload per round (identical for both runtimes): **LFW** detected `645` faces (`579` classified, `66` quality-rejected, `1` no-face, max `9` faces/img); **WIDER** detected `1,219` faces (`363` classified, `856` quality-rejected, `14` no-face, max `105` faces/img).

---

## 3. Detection Only (`/v1/detect`)

| Dataset | Runtime | Mean HTTP | P95 | Sequential Throughput | CPU / Req |
| --- | --- | ---: | ---: | ---: | ---: |
| LFW | Python | 15.95 ms | 16.57 ms | 62.64 img/s | 21.28 ms |
| LFW | C++/Go | **14.69 ms (-7.90%)** | 15.32 ms | 68.02 img/s | 20.03 ms |
| WIDER | Python | 19.32 ms | 22.47 ms | 51.72 img/s | 25.19 ms |
| WIDER | C++/Go | **16.48 ms (-14.69%)** | 18.68 ms | 60.44 img/s | 22.39 ms |

---

## 4. Memory, Startup & Output Parity

| Runtime | Median Peak RSS | 3-Process Peak RSS | Median Startup |
| --- | ---: | --- | ---: |
| Python | 1,012.89 MiB | `1,012.89 / 1,043.66 / 1,002.08` MiB | 796.20 ms |
| C++/Go | **974.42 MiB (-3.80%)** | `891.22 / 989.34 / 974.42` MiB | 466.89 ms |

- **Parity (12/12 comparisons passed)**: Face counts, boxes, scores, quality decisions, candidate order, and `0.95` acceptance matched across every round (`max prob diff 3.58e-7`, `max quality diff 2.22e-16`). All 942 classified faces on these non-seiyuu datasets routed to `review` (0 auto-accepts; does not establish a 0% open-set false-accept rate).
- **Evidence**: Local ignored `data/experiments/standard-bench-20261028/` (`manifest.json` SHA-256 `0e83d3bf7850154b18ed0b5373076b225dc05b93a469e6f95b8f2e5ad19d3bde`; `results.json` `76192b483dbb6122a35ce8fb7a4731f4d459e83170c6f2c936b7a5439a22b7db`; audited across all 9,072 requests).
