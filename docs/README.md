# Documentation Hub

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Welcome to the **Seiyuu FaceID** documentation. Every maintained Markdown file in this repository is available in **English (`.md`)**, **Simplified Chinese (`.zh-CN.md`)**, and **Japanese (`.ja.md`)** via the language bar at the top of each page.

> [!NOTE]
> The default local model and CI-pinned release contain **50 identities**, while the separately published `models-5cc19e9d5b1a30aa` release contains **606 identities**. Always check the model SHA-256 and evaluation protocol when comparing metrics.

---

## 🧭 Getting Started & Core Reference

| Guide | What You Will Find |
| --- | --- |
| [Project Overview](../README.md) | Quick Start (Python & Docker), pipeline diagram, and feature highlights |
| [HTTP API Reference](API.md) | Endpoints, upload limits, auth, response schemas, error codes, and Python client |
| [Detection OpenAPI Spec](detect.openapi.yaml) | Standalone OpenAPI YAML ready to import into API clients |
| [Technical Architecture](TECHNICAL_ARCHITECTURE.md) | Deep dive into detection, alignment, dual-backbone fusion, and runtime design |
| [Native Runtime Overview](../native/README.md) · [Design](../native/DESIGN.md) | C++17 inference core + Go HTTP server architecture |

## 🚢 Deployment & Operations

| Guide | Best For |
| --- | --- |
| [Docker & Offline Linux Deployment](DEPLOY_LINUX.md) | Standard Docker Compose setup, multi-arch Docker Hub CI, and air-gapped `.tar.gz` bundles |
| [Native Python + systemd Deployment](DEPLOY_NATIVE_LINUX.md) | Bare-metal Debian/Ubuntu without Docker |
| [C++ / Go Native Deployment](NATIVE_CPP_GO.md) | Building, exporting (`--flush-denormals`), validating, and running the zero-Python service |
| [Intel N150 Tuning Guide](N150.md) | CPU/latency tradeoffs, `configs/n150.yaml`, and target-host benchmarking |
| [CI/CD & Release Automation](CI_CD.md) | GitHub Actions workflows, deployment artifacts, and model release triggers |
| [Local Deployment Bundle README](../deploy/README.md) | Operator runbook included inside `package_deployment.py` bundles |
| CI Bundle Runbooks | [Docker](../deploy/ci/docker.md) · [Python](../deploy/ci/python.md) · [Native C++/Go](../deploy/ci/native.md) |
| [Model Release Inputs](../release/README.md) | Metadata files used to publish verified model archives to GitHub Releases |

## 📦 Models, Data & Training

| Guide | What You Will Find |
| --- | --- |
| [Model Bundles & Licenses](../models/README.md) | Directory layout, ONNX preprocessing specs, SHA-256 verification, and upstream terms |
| [Local Data Layout](../data/README.md) | Folder structure for raw photos, aligned crops, review records, and frozen features |
| [Classifier Training & Search](../training/README.md) | Reproducing the logistic regression head, running evaluations, and comparing candidates |

## 📊 Evaluation & Benchmarks

| Report | Scope |
| --- | --- |
| [606-Identity Model Evaluation](MODEL_ACCURACY_20261103.md) | 606-identity release metrics (`99.38%` Top-1), checksums, and label caveats |
| [50-Identity Classifier Optimization](CLASSIFIER_OPTIMIZATION.md) | Historical 50-identity head search (`98.48%` Top-1) and parallel backbone speedup |
| [Intel N150 Hardware Benchmark](N150_BENCHMARK.md) | Three-way HTTP baselines, FTZ/DAZ measurements (~0.68 s/req), and production cutover |
| [LFW / WIDER FACE Runtime Comparison](STANDARD_DATASET_BENCHMARK.md) | Python vs. C++/Go latency and memory across 9,072 timed HTTP requests on M4 Pro |
| [LFW / WIDER FACE Accuracy Protocols](STANDARD_DATASET_ACCURACY.md) | LFW 6,000-pair verification (`99.13%`) and WIDER FACE validation AP |
| [Documentation Figures](figures/README.md) | Sources and scripts for reproducing evaluation and architecture figures |

## 🗂️ Historical Implementation Plans

Historical plans preserve architectural decisions recorded on their stated dates:

- [HTTP API implementation (2026-10-21)](superpowers/plans/2026-10-21-http-api.md)
- [Sample-count study (2026-10-21)](superpowers/plans/2026-10-21-sample-size.md)
- [Classifier optimization (2026-10-27)](superpowers/plans/2026-10-27-classifier-optimization.md)
- [N150 runtime plan (2026-10-27)](superpowers/plans/2026-10-27-n150-runtime.md)
- [CI delivery plan (2026-10-28)](superpowers/plans/2026-10-28-ci-deployments.md)

Repository contribution and release conventions are documented in [AGENTS.md](../AGENTS.md).
