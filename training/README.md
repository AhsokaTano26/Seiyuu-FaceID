# Classifier Training & Optimization

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

The deployed classifier is a multinomial logistic regression head (`C=1`, balanced class weights, seed `20261014`) trained on fused frozen **AdaFace IR101 + InsightFace R50** embeddings. Training uses `scikit-learn 1.9.1`, while inference runs purely on NumPy + ONNX Runtime.

## Reproduce the Default 50-Identity Classifier

Source-group-disjoint frozen features are stored locally in `data/training/` (3,574 train + 490 validation = 4,064 fit rows; 1,051 held-out test rows are excluded from fitting).

```bash
# 1. Fit the classifier (writes to a new path; never overwrites models/selected/)
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# 2. Evaluate using frozen features
uv run python tools/evaluate.py

# 3. Re-extract features from aligned crops to verify end-to-end ONNX parity
uv run python tools/evaluate.py --reextract
```

> [!TIP]
> Adding new photos or identities requires reviewing labels in the Streamlit UI, preparing a fresh split, and training a new head. Deploying the new `classifier.npz` is a separate manual step.

## Compare Candidate Heads & Benchmark Backbones

```bash
# Search 50 fixed classifier configurations using 3 source-component-disjoint folds
uv run --extra training python tools/optimize_classifier.py --output data/experiments/head-search

# Benchmark dual-backbone thread settings
uv run python tools/benchmark_classifier.py --threads 1 2 4 --output data/experiments/backbone-speed.json
```

### Search Protocol & Caveats

- **Selection criteria**: Pooled Top-1 → supported-class Macro-F1 → log loss across 3 source-component-disjoint OOF folds (single-component identities remain training-only and are excluded from OOF metrics).
- **No retuning on holdout**: The winning head is exported before evaluating on the second development split and the historical test set.
- **Historical reuse caveat**: Because the historical 50-identity test set was reused in earlier model selection, an independent generalization estimate requires a fresh test set. In the 2026-10-27 search, the existing deployed head was retained because the candidate regressed on the historical test; speedup came instead from parallelizing the two frozen backbones. See [Classifier Optimization Report](../docs/CLASSIFIER_OPTIMIZATION.md).
- **606-identity release**: Uses a separate frozen dataset and head; see the [606-identity evaluation report](../docs/MODEL_ACCURACY_20261103.md).
