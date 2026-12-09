# Model Release Inputs

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

This directory holds the public, content-addressed metadata that drives CI model verification and GitHub Release publication:

| File | Purpose |
| --- | --- |
| `model-source.json` | Pins the downloadable model-only archive URL, archive SHA-256, and every allowed member's digest and byte size (currently bootstrapped from `v0.1.0`) |
| `training.json` | Public aggregate identity counts exported from the verified train+val fitting rows (bound to the classifier SHA-256 and built-in label order; excludes test rows) |

## How Model Releases Trigger Deployment CI

- Publishing a `models-<content-digest>` Release triggers deployment CI for those weights paired with `main` (human publish → `release.published`; CI publish → `tools/publish_models.py --dispatch`).
- Model-triggered runs stop after delivering deployment bundles (preventing recursive model publication). Re-run for any existing tag via `workflow_dispatch` (`model_tag`).
- **Strict exclusions**: Photos, sample-level labels, raw features, evaluation data, deployment code, and API keys are never published to GitHub Releases.

See [CI/CD Guide](../docs/CI_CD.md) and [Release Conventions](../AGENTS.md).
