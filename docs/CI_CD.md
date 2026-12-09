# CI/CD, Deployment Artifacts & Model Releases

[English](CI_CD.md) | [简体中文](CI_CD.zh-CN.md) | [日本語](CI_CD.ja.md)

The workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) validates code and publishes **three deployment bundles**, **multi-arch Docker images**, and **content-addressed model-only GitHub Releases** on pushes to `main`, `v*.*.*` tags, manual runs, or `models-<digest>` Release publications. Pull requests run validation only.

## Deliverables at a Glance

| Delivery | Where to Download | Contents & Target |
| --- | --- | --- |
| **Docker Compose Bundle** | Actions Artifact `seiyuu-faceid-docker-<sha>` + Docker Hub `tano26/seiyuu-faceid` | Compose files, standard/N150 configs, pinned image tag, `fetch_models.py` (`linux/amd64`, `linux/arm64`) |
| **Native Python Bundle** | Actions Artifact `seiyuu-faceid-python-<sha>` | Python source, `uv.lock`, configs, systemd template, `fetch_models.py` (tested on `linux/amd64`) |
| **Native C++ / Go Bundle** | Actions Artifact `seiyuu-faceid-native-linux-amd64-<sha>` | Pre-built Ubuntu 22.04 (`glibc 2.35+`) binary, `lib/`, licenses, FTZ + compatible model JSONs, systemd template, `fetch_models.py` |
| **Model-Only Release** | GitHub Releases `models-<16-char-sha256>` | Verified ONNX weights, `classifier.npz`, `SHA256SUMS`, `TRAINING_SAMPLES.csv`, `TRAINING_PROVENANCE.json`, `MODEL_LICENSES.md` |

- Actions Artifacts are retained for **14 days** (download for long-term storage or rebuild from source; see [GitHub Artifacts Docs](https://docs.github.com/en/actions/tutorials/store-and-share-data)).
- Deployment bundles never duplicate ~400 MB weights; each includes `release/model-source.json` and `tools/fetch_models.py` (supports offline `--archive /path/to/models.tar.gz`, requires Python 3.11+ only for initial fetch).

---

<a id="检查与发布顺序"></a>

## 1. Pipeline Execution Order

1. **`prepare`**: Selects app revision and verified `model-inputs` (validates allowlist, digests, `SHA256SUMS`, labels, and fitting counts).
2. **`quality`**: Locked dependencies, Ruff, full Python `pytest`, compilation, and `actionlint`.
3. **`deployments`**: Builds Docker Compose & Python bundles, extracts into fresh dirs, boots the Python HTTP service, and smoke-tests `/ready`, auth, `/v1/model`, `/v1/detect`, and `/v1/recognize`.
4. **`native`**: Builds C++/Go on Ubuntu 22.04, runs CTest & Go tests, exports FTZ + compatible JSONs, checks Python/C++ parity on synthetic crops, and smoke-tests the packaged native server.
5. **`docker`**: Builds & pushes `linux/amd64` + `linux/arm64` Python API images (`latest` on `main`, `sha-<commit>`, version tag, or `models-<digest>` on model runs).
6. **`models`**: Runs on app builds only; publishes or reuses the content-addressed model Release and dispatches `Model <tag>` deployment CI without creating a loop.

---

<a id="模型-release-的边界"></a>

## 2. Model Release Rules (`AGENTS.md`)

Model Releases attach **only** these five verified files: `seiyuu-faceid-models.tar.gz`, `SHA256SUMS`, `TRAINING_SAMPLES.csv`, `TRAINING_PROVENANCE.json`, and `MODEL_LICENSES.md`. Application code, Compose files, deployment archives, photos, raw features, evaluation data, and API keys are strictly excluded.

- Deterministic tar archives (fixed timestamps/order/mode/ownership); first 16 hex chars of archive SHA-256 form the tag (`models-<digest>`). Identical archives reuse existing Releases.
- New Releases start as drafts and flip public only after every attachment's size and GitHub digest pass verification.

---

<a id="凭据与后续更新"></a>

## 3. Credentials & Triggering Model Updates

- **Secrets**: Only `DOCKERHUB_TOKEN` is required (`tano26/seiyuu-faceid`). Model Releases use built-in `GITHUB_TOKEN` (`contents: write`, `actions: read` scoped to the `models` job only).
- **Updating weights**:
  1. Export verified aggregate training counts locally: `uv run python tools/export_training_metadata.py --output /tmp/training-new.json`, then update `release/training.json` and `release/model-source.json`.
  2. Publish a `models-<digest>` Release (human publication triggers `release.published`; CI uses `tools/publish_models.py --dispatch`).
  3. Rebuild deployment bundles for any existing model Release manually:
     ```bash
     gh workflow run ci.yml --ref main -f model_tag=models-0123456789abcdef
     ```
  See [GitHub Token Rules](https://docs.github.com/en/actions/concepts/security/github_token) and [Workflow Triggers](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflows).
