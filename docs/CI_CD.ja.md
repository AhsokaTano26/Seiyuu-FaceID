# CI/CD・3 系統配備成果物・モデル Release パイプライン

[English](CI_CD.md) | [简体中文](CI_CD.zh-CN.md) | [日本語](CI_CD.ja.md)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) は `main` へのプッシュ、`v*.*.*` タグ、手動実行、`models-<digest>` Release 公開を契機に **3 系統の配備バンドル**・**マルチアーチ Docker イメージ**・**モデル専用 GitHub Release** を生成します（PR は検証のみ）。

## 成果物一覧

| 成果物 | 取得先 | 内容・対象 |
| --- | --- | --- |
| **Docker Compose 版** | Actions Artifact `seiyuu-faceid-docker-<sha>` + Docker Hub `tano26/seiyuu-faceid` | Compose・標準/N150 設定・固定タグ・`fetch_models.py`（`linux/amd64` / `arm64`） |
| **ネイティブ Python 版** | Actions Artifact `seiyuu-faceid-python-<sha>` | Python ソース・`uv.lock`・設定・systemd・`fetch_models.py` |
| **ネイティブ C++ / Go 版** | Actions Artifact `seiyuu-faceid-native-linux-amd64-<sha>` | Ubuntu 22.04（`glibc 2.35+`）ビルド済実行体・`lib/`・FTZ/互換 JSON・systemd・`fetch_models.py` |
| **モデル専用 Release** | GitHub Releases `models-<16桁SHA256>` | ONNX 重み・`classifier.npz`・`SHA256SUMS`・`TRAINING_SAMPLES.csv`・`TRAINING_PROVENANCE.json`・`MODEL_LICENSES.md` |

Artifacts 保持期間は **14 日間**。オフラインモデル取得は `python3 tools/fetch_models.py --archive /path/to/models.tar.gz` を使用します。

<a id="检查与发布顺序"></a>

## 1. 実行順序

1. `prepare`（コミットとモデル入力検証）→ 2. `quality`（依存・Ruff・pytest・actionlint）→ 3. `deployments`（Docker/Python パッケージ実起動確認）→ 4. `native`（Ubuntu 22.04 ビルド・整合性・実起動確認）→ 5. `docker`（`linux/amd64` / `arm64` 公開）→ 6. `models`（アプリビルド時のみモデル専用 Release 公開と再帰防止付きディスパッチ）。

<a id="模型-release-的边界"></a>

## 2. モデル Release 規約（`AGENTS.md`）

添付はモデルアーカイブ・`SHA256SUMS`・`TRAINING_SAMPLES.csv`・`TRAINING_PROVENANCE.json`・`MODEL_LICENSES.md` の 5 点のみ。コード・配備資料・写真・生特徴量・API キーは除外します。

<a id="凭据与后续更新"></a>

## 3. 認証情報と手動トリガー

必要な Secret は `DOCKERHUB_TOKEN` のみ（モデル公開は組み込み `GITHUB_TOKEN`）。既存モデル Release 向けの再ビルド：

```bash
gh workflow run ci.yml --ref main -f model_tag=models-0123456789abcdef
```
