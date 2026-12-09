# CI/CD、三类部署交付物与模型 Release 流水线

[English](CI_CD.md) | [简体中文](CI_CD.zh-CN.md) | [日本語](CI_CD.ja.md)

工作流 [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 在推送 `main`、推送 `v*.*.*` 版本标签、手动触发或发布 `models-<摘要>` Release 时运行，交付**三类部署包**、**多架构 Docker 镜像**与**纯模型 GitHub Release**。PR 仅执行构建与校验，不触发发布。

## 交付物一览

| 交付类型 | 下载位置 | 内容与目标平台 |
| --- | --- | --- |
| **Docker Compose 包** | Actions Artifact `seiyuu-faceid-docker-<sha>` + Docker Hub `tano26/seiyuu-faceid` | Compose 编排、标准/N150 配置、固定提交镜像标签与 `fetch_models.py`（`linux/amd64`、`linux/arm64`） |
| **原生 Python 包** | Actions Artifact `seiyuu-faceid-python-<sha>` | Python 源码、`uv.lock`、配置、systemd 模板与 `fetch_models.py`（CI 在 `linux/amd64` 验收） |
| **原生 C++ / Go 包** | Actions Artifact `seiyuu-faceid-native-linux-amd64-<sha>` | Ubuntu 22.04（`glibc 2.35+`）预编译程序、`lib/`、许可、FTZ/兼容模型 JSON、systemd 模板与 `fetch_models.py` |
| **纯模型 Release** | GitHub Releases `models-<16位SHA256>` | 校验后的 ONNX 权重、`classifier.npz`、`SHA256SUMS`、`TRAINING_SAMPLES.csv`、`TRAINING_PROVENANCE.json`、`MODEL_LICENSES.md` |

- Actions Artifacts 保留 **14 天**（长期留存请自行下载或从仓库复现；参考 [GitHub Artifacts 文档](https://docs.github.com/en/actions/tutorials/store-and-share-data)）。
- 部署包不重复打包 ~400 MB 权重，均通过 `release/model-source.json` 与 `tools/fetch_models.py` 校验下载（离线支持 `--archive /路径/模型归档.tar.gz`，仅首次下载需 Python 3.11+）。

---

<a id="检查与发布顺序"></a>

## 1. 检查与发布顺序

1. **`prepare`**：确定应用提交与已校验的 `model-inputs`（核验白名单、哈希、`SHA256SUMS`、标签与实际训练样本数）。
2. **`quality`**：锁定依赖、Ruff、全量 Python `pytest`、编译检查与 `actionlint`。
3. **`deployments`**：构建 Docker Compose 与 Python 包，解压到全新目录启动 Python HTTP 服务并实测 `/ready`、鉴权、`/v1/model`、`/v1/detect`、`/v1/recognize`。
4. **`native`**：在 Ubuntu 22.04 编译 C++/Go，运行 CTest 与 Go 测试，导出 FTZ 与兼容 JSON，在随机裁剪上对比 Python/C++ 一致性并实测打包后的原生服务。
5. **`docker`**：构建并推送 `linux/amd64` + `linux/arm64` Python API 镜像（`main` 更新 `latest` 与 `sha-<提交>`，版本标签不覆盖 `latest`，模型触发另打 `models-<摘要>` 标签）。
6. **`models`**：仅在应用构建运行；生成或复用按内容寻址的纯模型 Release，并显式派发 `Model <tag>` 部署 CI，避免循环触发。

---

<a id="模型-release-的边界"></a>

## 2. 模型 Release 边界（遵循 `AGENTS.md`）

模型 Release 附件**严格限定**为 5 个文件：`seiyuu-faceid-models.tar.gz`、`SHA256SUMS`、`TRAINING_SAMPLES.csv`、`TRAINING_PROVENANCE.json`、`MODEL_LICENSES.md`。严禁上传应用代码、部署包、Compose、API 文档、照片、原始特征、评测数据或密钥。

- 模型归档使用固定时间戳/文件序/权限，归档 SHA-256 前 16 位作为版本号 `models-<摘要>`，相同内容直接复用旧 Release。
- 新 Release 先创建草稿，全部附件大小与 GitHub 摘要核验通过后才转为公开。

---

<a id="凭据与后续更新"></a>

## 3. 凭据配置与模型更新触发

- **凭据**：仅需配置 `DOCKERHUB_TOKEN`（推送 `tano26/seiyuu-faceid`）；模型发布复用内置 `GITHUB_TOKEN`（仅 `models` 作业声明 `contents: write` 与 `actions: read`）。
- **更新模型权重**：
  1. 本地导出核实后的训练统计：`uv run python tools/export_training_metadata.py --output /tmp/training-new.json`，更新 `release/training.json` 与 `release/model-source.json`。
  2. 发布 `models-<摘要>` Release（人工发布触发 `release.published`；CI 通过 `tools/publish_models.py --dispatch` 触发）。
  3. 为任意已有模型 Release 手动重新构建部署包：
     ```bash
     gh workflow run ci.yml --ref main -f model_tag=models-0123456789abcdef
     ```
  参考 [GitHub Token 规则](https://docs.github.com/en/actions/concepts/security/github_token) 与 [工作流触发规则](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflows)。
