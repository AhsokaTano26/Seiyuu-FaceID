# 50-Identity Classifier Optimization & Parallel Backbone Speedup (2026-10-27)

[English](CLASSIFIER_OPTIMIZATION.md) | [简体中文](CLASSIFIER_OPTIMIZATION.zh-CN.md) | [日本語](CLASSIFIER_OPTIMIZATION.ja.md)

## TL;DR

- **Classifier head**: After searching **50 candidate configurations** under 3-fold source-component-disjoint CV, the winning candidate regressed on the historical holdout (`98.29%` vs. `98.48%`) and routed more samples to `review` (`65` vs. `40`). **The existing deployed head was retained.**
- **Runtime speedup**: Running **AdaFace IR101** and **InsightFace R50** in parallel (`runtime.parallel_backbones: true`, 2 threads/backbone) reduced mean crop feature-extraction latency by **32.8%** (`77.61 → 52.12 ms`) across all 1,051 holdout crops with **elementwise identical outputs**.

---

## 1. Parallel Dual-Backbone Speedup

### Controlled 16-Crop Benchmark (macOS 26.6.2 ARM64, ORT 1.29.0)

16 crops from distinct source groups × 3 repetitions, interleaved sequential vs. parallel with separate warmups:

| Intra-Op Threads / Backbone | Sequential Mean | Parallel Mean | Speedup Ratio |
| --- | ---: | ---: | ---: |
| 1 | 101.31 ms | 56.40 ms | **1.80×** |
| **2 (adopted)** | **78.39 ms** | **54.22 ms** | **1.45× (-30.8%)** |
| 4 | 58.42 ms | 40.47 ms | 1.44× |

- At the adopted 2 threads/backbone, P95 fell from `86.32 ms` to `61.04 ms`, and all 48/48 sampled outputs were elementwise identical.
- `configs/default.yaml` enables `runtime.parallel_backbones: true` (~4 compute threads peak; older configs without this key default to sequential). On constrained CPUs, set `runtime.parallel_backbones: false` or use `configs/n150.yaml`.

### Full 1,051-Crop Holdout Verification

| Metric (1,051 Holdout Crops) | Sequential | Parallel (`runtime.parallel_backbones: true`) |
| --- | ---: | ---: |
| Mean Feature-Extraction Time | 77.61 ms | **52.12 ms (-32.8%)** |
| P95 Feature-Extraction Time | 79.35 ms | **55.40 ms (-30.2%)** |
| Top-1 / Top-5 / Macro-F1 (49 classes) | 98.48% / 99.14% / 99.10% | **Identical (elementwise)** |
| Max diff vs. historical frozen archive | Features `9.16e-7` · Probs `3.52e-6` | **Identical** |

*(Note: Crop-level timings exclude image decoding, detection, quality checks, and HTTP overhead; measure end-to-end throughput separately on target Linux hosts.)*

---

## 2. 50-Candidate Classifier Head Search

### Protocol

- **Data**: 5,115 reviewed faces across 50 identities → `4,064` dev samples (`2,513` transitive source components) + `1,051` excluded historical test samples. Two single-component identities stayed train-only, leaving `4,062` OOF samples across `48` classes (all 50 classes present in every training fold).
- **Search space (50 locked candidates)**:
  - Standardized LR: 6 `C` × 2 class-weight × 3 AdaFace/R50 block weights = **36**
  - Unstandardized LR: 4 `C` × 2 class-weight = **8**
  - Source-component-equal-weight LR: 3 `C` × 2 class-weight = **6**
- **Ranking rule**: Pooled OOF Top-1 → supported-class Macro-F1 → log loss → fixed tie-break order. The winning configuration (`StandardScaler` + LR, `C=0.1`, `class_weight="balanced"`, AdaFace block weight `0.75`, folded into scaler params with `0` export error) was locked before touching the holdout.

### Results: Current Head vs. Search Winner

| Evaluation Scope | Current Deployed Head | Search Winner |
| --- | ---: | ---: |
| Selection OOF (seed `20261027`, `N = 4,062`) | 3,977 (97.91%) | **3,986 (98.13%)** |
| Second-Split OOF (seed `20261028`, `N = 4,062`) | 3,981 (98.01%) | **3,988 (98.18%)** |
| **Historical Holdout Top-1 (`N = 1,051`)** | **1,035 (98.48%)** | 1,033 (98.29%) |
| Holdout Component Macro Accuracy | **98.65%** | 98.36% |
| Holdout Macro-F1 (49 supported classes) | **99.10%** | 96.96% |
| Auto-Accepted at `0.95` (false accepts) | **1,011** (4) | 986 (4) |
| Routed to `review` | **40** | 65 |

### Why the Existing Head Was Kept

- The candidate fixed **0** of the 16 existing errors, introduced **2 new errors**, and increased `review` referrals from 40 to 65.
- A 10,000-rep paired component bootstrap (seed `20261029`, across 676 holdout source components) gave a descriptive 95% interval of **-0.545 to 0.000 pp** for the candidate's Top-1 delta.
- Both OOF splits and the historical holdout share reuse/selection bias; meaningful future gains require fresh, independently sourced photos and a brand-new test set (plus separate out-of-gallery data for open-set rejection).

---

## 3. Reproduction & Evidence

```bash
uv run --extra training python tools/optimize_classifier.py --output data/experiments/new-head-search
uv run python tools/benchmark_classifier.py --threads 1 2 4 --output data/experiments/new-speed.json
uv run python tools/evaluate.py --reextract
uv run pytest && uv run ruff check .
```

Local ignored artifacts: `data/experiments/classifier-search-20261027/`, `data/experiments/classifier_speed_20261027.json`, `data/experiments/runtime-parallel-20261027/`. Verification passed 131 tests, Ruff, and `git diff --check`. References: [scikit-learn grouped CV](https://scikit-learn.org/stable/modules/cross_validation.html) · [ORT threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).
