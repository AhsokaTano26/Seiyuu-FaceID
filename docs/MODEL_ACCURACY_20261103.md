# 606-Identity Model Accuracy Report (`models-5cc19e9d5b1a30aa`)

[English](MODEL_ACCURACY_20261103.md) | [简体中文](MODEL_ACCURACY_20261103.zh-CN.md) | [日本語](MODEL_ACCURACY_20261103.ja.md)

**Report Date**: 2026-11-03 (training completed 2026-11-03 03:06:50 UTC+8)

## TL;DR

| Metric (606-Identity Holdout, `N = 8,759`) | Result |
| --- | ---: |
| **Top-1 Accuracy** | **99.38%** (8,705 / 8,759) |
| **Top-5 Hit Rate** | **99.63%** (8,727 / 8,759) |
| **Macro-F1 / Balanced Accuracy** | **99.16%** / **99.34%** |
| **Auto-Accept Precision (`p ≥ 0.95`)** | **99.83%** (8,578 / 8,593) |
| **Auto-Accept Coverage (`p ≥ 0.95`)** | **98.10%** (8,593 / 8,759) |
| **False Auto-Accepts** | **15** (0.17% of holdout) |

> [!IMPORTANT]
> These metrics measure agreement with **folder-derived labels** on filtered single-face crops of known identities. Labels were not hand-verified image by image, so these figures do **not** represent real-world recognition rates on arbitrary photos or unknown people.

---

## 1. Model Versions & Fingerprints

Always identify models by their **Release tag and classifier SHA-256** — code versions or local folder names alone cannot distinguish them. (The historical `v0.1.0` release uses the 50-identity head; this workspace's `models/selected/classifier.npz` still holds the 50-identity file, while 606-identity artifacts live under `data/experiments/transfer_20261103/mac/full/candidate/`.)

| Property | Official 606-Identity Model (Main) | Historical 50-Identity Reference |
| --- | --- | --- |
| **Release Tag** | [`models-5cc19e9d5b1a30aa`](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-5cc19e9d5b1a30aa) | [`models-ca1a34fb7a63a38f`](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-ca1a34fb7a63a38f) |
| **Built-in Identities** | **606** (all 606 in test) | **50** (49 in test) |
| **Fitting Faces** | 49,858 | 4,064 |
| **Holdout Test Faces** | 8,759 | 1,051 |
| **Architecture** | Frozen AdaFace IR101 + R50 → StandardScaler + Multinomial Logistic Regression | Same backbone & head type, different identity set |
| **Head SHA-256 (full)** | `b0121a7e86d4d100b1b6c419fa2832aeddd14cb69908b62e75de7b3cf6eeb381` | `c9dcffea88abfb014bb62651412b3ce818cf0e6fa8c52c494caaebe5b08b45be` |
| **Deployment `model_id`** | `b929a36dce6a6d3a29aa17b87f0685b5faea31538d993a7ae761d7bfb2baa582` | — |

---

## 2. Data Pipeline & Training Scope

Training retained the original FP32 dual backbones (`StandardScaler + LogisticRegression(C=1, class_weight="balanced", max_iter=1500)`, model seed `20261014`, split seed `20261103`).

- **Filtering rules**: Single detected face only, detector score ≥ `0.8`, face short edge ≥ `48 px`, Laplacian sharpness ≥ `20.0`.
- **Deduplication**: Transitive duplicate components via original SHA-256, crop SHA-256, and perceptual hash (Hamming distance ≤ `4`); cross-label components were dropped, and each identity required ≥ `10` surviving source components.

| Pipeline Stage | Count | Notes |
| --- | ---: | --- |
| Candidate identities | 667 | After folder filtering & alias normalization |
| Original images queued | 258,670 | Raw images |
| Filtered out by preprocessing | 197,907 | Multi-face, no-face, low confidence, quality, read errors |
| Single-face crops before dedup | 60,763 | — |
| Exact duplicates removed | 749 | — |
| Cross-identity duplicate components removed | 1,033 | — |
| Identities dropped (< 10 components) | 364 | Face records |
| **Final Clean Pool** | **58,617** | **606 identities** |
| → Original Train + Val (**Actual Fit Pool**) | **49,858** | `41,067 + 8,791`; scaler & head fitted here only |
| → **Holdout Test Set** | **8,759** | Excluded from fitting & training-count totals |

Per-identity training counts are published in [TRAINING_SAMPLES.csv](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/download/models-5cc19e9d5b1a30aa/TRAINING_SAMPLES.csv).

---

## 3. Accuracy Summary & Historical Context

> [!NOTE]
> The 50-identity and 606-identity models use **different datasets, identity lists, and label-review levels**. Side-by-side numbers describe each version independently and do **not** claim an apples-to-apples accuracy gain.

| Metric | Historical 50-Identity (`N = 1,051`) | Official 606-Identity (`N = 8,759`) |
| --- | ---: | ---: |
| Top-1 Accuracy | 98.48% (1,035 / 1,051) | **99.38% (8,705 / 8,759)** |
| Top-1 Errors | 16 | 54 |
| Top-5 Hit Rate | 99.14% (1,042 / 1,051) | **99.63% (8,727 / 8,759)** |
| Macro-F1 (supported classes: 49 vs 606) | 99.10% | **99.16%** |
| Balanced Accuracy (macro recall) | 99.12% | **99.34%** |
| Auto-Accept Precision (`p ≥ 0.95`) | 99.60% (1,007 / 1,011) | **99.83% (8,578 / 8,593)** |
| Auto-Accept Coverage (`p ≥ 0.95`) | 96.19% (1,011 / 1,051) | **98.10% (8,593 / 8,759)** |
| Correct Auto-Return Rate (of all test faces) | 95.81% (1,007 / 1,051) | **97.93% (8,578 / 8,759)** |
| False Auto-Accepts / Flagged for Review | 4 / 40 | **15 / 166** |

![Figure 1. Descriptive metrics for the 50-identity and 606-identity models on their respective holdouts](figures/model_accuracy_20261103/model_version_metrics.png)

*Figure 1: Each panel reports independent holdout metrics at threshold `0.95` on a 0–100% scale. [PDF](figures/model_accuracy_20261103/model_version_metrics.pdf) · [SVG](figures/model_accuracy_20261103/model_version_metrics.svg).*

---

## 4. Understanding the `0.95` Threshold Breakdown

| Test Disposition | Top-1 Correct | Top-1 Incorrect | Total |
| --- | ---: | ---: | ---: |
| Auto-Accepted (`p ≥ 0.95`) | 8,578 | **15** | 8,593 (98.10%) |
| Flagged for Review (`p < 0.95`) | 127 | **39** | 166 (1.90%) |
| **Total** | **8,705 (99.38%)** | **54 (0.62%)** | **8,759 (100%)** |

- **99.83% (`8,578 / 8,593`)** is conditional precision among auto-accepted predictions — it cannot replace overall Top-1 (`99.38%`).
- Of the **54** Top-1 errors, **39 (72.22%)** were routed to `review` and **15 (27.78%)** slipped through as false auto-accepts (**0.17%** of all 8,759 test faces). Routing to `review` triggers human inspection; it does not mean those errors were corrected.

![Figure 2. Threshold 0.95 disposition and 54-error breakdown for the 606-identity model](figures/model_accuracy_20261103/model606_threshold_outcomes.png)

*Figure 2: (a) Full holdout disposition (`N = 8,759`); (b) Breakdown of the 54 Top-1 errors. [PDF](figures/model_accuracy_20261103/model606_threshold_outcomes.pdf) · [SVG](figures/model_accuracy_20261103/model606_threshold_outcomes.svg).*

---

## 5. Per-Identity Sample Support

| Samples per Identity | Min | Median | Max |
| --- | ---: | ---: | ---: |
| Fitting Faces | 8 | **49** | 1,483 |
| Holdout Test Faces | 2 | **8** | 244 |

- **208 / 606 identities (34.32%)** have ≤ 5 test faces, and **353 (58.25%)** have ≤ 10. High aggregate accuracy (`99.38%`) does not prove uniform stability for low-sample identities.

![Figure 3. Per-identity fitting and holdout sample distributions for the 606-identity model](figures/model_accuracy_20261103/model606_sample_support.png)

*Figure 3: Identity counts across binned face-count intervals (bins have unequal widths). [PDF](figures/model_accuracy_20261103/model606_sample_support.pdf) · [SVG](figures/model_accuracy_20261103/model606_sample_support.svg).*

---

## 6. Boundaries & Limitations

1. **Folder labels**: Ground truth comes from folder names without per-image human review.
2. **Source independence**: Exact and perceptual duplicates were grouped, but shots from the same photobook or burst can still span splits.
3. **Filtered inputs**: Test crops required a single face with detector score ≥ `0.8` and quality pass; production uses detector threshold `0.5` and encounters multi-face, blurry, or no-face uploads.
4. **Closed-set only**: Every test face belongs to one of the 606 built-in identities; open-set rejection of unknown people or character artwork is uncalibrated.
5. **Non-paired comparison**: Comparing 50-id vs. 606-id under identical conditions requires a shared, hand-verified test set.

---

## 7. Evidence & Figure Reproduction

| Artifact | Purpose |
| --- | --- |
| [aggregate_metrics.json](figures/model_accuracy_20261103/aggregate_metrics.json) | Public aggregate metrics, bins, and evidence SHA-256 digests |
| [figure_manifest.json](figures/model_accuracy_20261103/figure_manifest.json) | Script, font, and output image SHA-256 digests |
| [quality_review.json](figures/model_accuracy_20261103/quality_review.json) | Historical acceptance snapshot |
| [606-Identity Release](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases/tag/models-5cc19e9d5b1a30aa) | Model archive, checksums, and `TRAINING_SAMPLES.csv` |
| [50-Identity Optimization](CLASSIFIER_OPTIMIZATION.md) · [N150 Benchmark](N150_BENCHMARK.md) | Historical 50-identity records |

Private local evidence lives under ignored `data/experiments/transfer_20261103/mac/full/` (`report.json`, `training/holdout_scores.npz`, `training/features_and_splits.npz`).

```bash
uv run --no-project --python 3.13 \
  --with matplotlib==3.10.9 --with numpy==2.5.4 \
  python tools/draw_model_accuracy_report.py
```

Figures are rendered from aggregate JSON only via [draw_model_accuracy_report.py](../tools/draw_model_accuracy_report.py) into 400 dpi PNG, editable PDF, and SVG using **Comic Sans MS** and **Resource Han Rounded CN**.
