# Local Data Layout

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Private photos, aligned crops, frozen features, and experiment artifacts are excluded from Git and will be absent in a fresh clone.

## Directory Structure

```text
data/
├── raw/                 # Original local photos (alongside ../images/)
├── aligned/             # Reviewed, 112×112 aligned faces & preparation metadata
├── training/            # Historical 50-identity frozen labels, source groups, splits & AdaFace+R50 features
├── review/              # Human face-selection and content/label review records
├── gallery/             # Source evaluation photos
├── query/               # Read-only batch classification inputs
├── runtime/
│   └── detections.jsonl # Rebuildable face-detection cache
└── experiments/         # Local experiment runs (including 606-identity training artifacts)
```

## Labeling & Split Rules

- Unclassified photos remain unlabeled.
- Character artwork / illustrations are excluded from real-person training labels and keep their own review status in `review/`.
- **Historical 50-identity pool**: 5,115 face records split into **3,574 train / 490 validation / 1,051 test**; the deployed head fits **4,064** rows (train + validation).
- **606-identity release**: Uses a separate dataset and head; see the [606-identity evaluation report](../docs/MODEL_ACCURACY_20261103.md).

## Running Evaluation

```bash
# Evaluate using saved frozen features in data/training/
uv run python tools/evaluate.py

# Re-extract features from aligned crops (requires matching files in data/aligned/)
uv run python tools/evaluate.py --reextract
```

> [!NOTE]
> Historical local photo cleanup removed some original photos and aligned crops. Confirm the required crop files exist before running `--reextract`. For preparing new splits or training a classifier, see the [Training Guide](../training/README.md).
