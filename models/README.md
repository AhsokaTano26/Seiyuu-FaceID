# Model Bundles & Licenses

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Model weights (~416 MiB) are excluded from Git and distributed separately via [GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases). PyTorch and scikit-learn are **not** required at runtime.

## Quick Download

```bash
# Download and SHA-256-verify the pinned bundle (requires Python 3.11+)
python3 tools/fetch_models.py

# Or extract and verify a previously downloaded archive offline
python3 tools/fetch_models.py --archive /path/to/models.tar.gz
```

## Expected Directory Layout

```text
models/
├── det_500m.onnx                    # SCRFD face detector (InsightFace buffalo_sc v0.7)
└── selected/
    ├── adaface_ir101.onnx           # Frozen AdaFace IR101 / WebFace12M backbone
    ├── w600k_r50.onnx               # Frozen R50 backbone (InsightFace buffalo_m v0.7)
    ├── classifier.npz               # StandardScaler + Logistic Regression weights & labels
    ├── manifest.json                # Source URLs & SHA-256 checksums (verified on startup)
    ├── MODEL_CARD.md                # Model scope and provenance
    ├── ADAFACE_LICENSE              # Upstream AdaFace MIT license notice
    ├── evaluation.json              # Optional: holdout evaluation evidence
    ├── holdout_scores.npz           # Optional: holdout score archive
    └── runtime_verification.json    # Optional: ONNX re-extraction parity evidence
```

Preserve all files in `models/selected/` when copying or migrating an installation.

## Model Components & Preprocessing

| File | Source | Input Spec | Output & Postprocessing |
| --- | --- | --- | --- |
| `det_500m.onnx` | [InsightFace buffalo_sc v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip) | Resized up to `640×640` | Bounding boxes, detector scores, 5 facial landmarks |
| `selected/adaface_ir101.onnx` | [AdaFace official checkpoint](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view) / [repo](https://github.com/mk-minchul/AdaFace) | BGR NCHW `112×112`, `(pixel/255 - 0.5) / 0.5` | 512-D unit embedding |
| `selected/w600k_r50.onnx` | [InsightFace buffalo_m v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) | RGB NCHW `112×112`, `pixel/127.5 - 1` | 512-D embedding (L2-normalized at runtime) |
| `selected/classifier.npz` | Locally fitted | `[AdaFace, R50] / √2` (1024-D) | Float32 standardization + stable multinomial softmax over built-in identities |

## Available Model Versions

| Version | Identities | Notes |
| --- | ---: | --- |
| Default local bundle & `release/model-source.json` | 50 | Pinned by CI and `tools/fetch_models.py` |
| Published `models-5cc19e9d5b1a30aa` | 606 | Separate dataset and release; see [606-identity report](../docs/MODEL_ACCURACY_20261103.md) |

Always verify the classifier SHA-256 and `manifest.json` when selecting or upgrading a bundle.

## Upstream License Terms

- **Project Code**: MIT License ([LICENSE](../LICENSE)).
- **AdaFace (`adaface_ir101.onnx`)**: Upstream MIT notice retained in `selected/ADAFACE_LICENSE`.
- **InsightFace (`det_500m.onnx`, `w600k_r50.onnx`)**: Code is MIT-licensed, but published pretrained weights are restricted to **non-commercial research** under upstream InsightFace terms. This repository's MIT license does not override upstream weight restrictions.
