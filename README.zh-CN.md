<div align="center">

# Seiyuu FaceID

**本地优先的 CPU 人脸检测与声优身份识别系统 —— 零云端依赖，开箱即用。**

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

[![CI](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml/badge.svg)](https://github.com/AhsokaTano26/Seiyuu-FaceID/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/docker/v/tano26/seiyuu-faceid?label=Docker%20Hub&sort=semver)](https://hub.docker.com/r/tano26/seiyuu-faceid)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.29.0-005CED)](models/README.zh-CN.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[快速开始](#-快速开始) · [工作原理](#-工作原理) · [模型与评测](#-模型版本与评测基准) · [HTTP API](#-http-api) · [部署方案](#-部署方案一览) · [完整文档](docs/README.zh-CN.md)

</div>

---

**Seiyuu FaceID** 是一套自托管的人脸检测与监督身份分类系统，采用 **SCRFD + AdaFace IR101 + InsightFace R50 + StandardScaler + 逻辑回归** 流水线。推理全程通过 ONNX Runtime 在 CPU 上本地运行——无需 GPU、无需推理期 PyTorch，也不调用任何外部识别 API。

## ✨ 核心特性

- **100% 本地与离线运行**：检测、五点对齐、双骨干特征提取与分类全部在自有 CPU 上完成。
- **双骨干高精度融合**：并联融合冻结的 **AdaFace IR101** 与 **InsightFace R50** 特征（50 身份留出集 Top-1 `98.48%`；606 身份发布版 Top-1 `99.38%`；LFW 验证 `99.13%`）。
- **生产级 HTTP API**：同时提供 **Python (FastAPI)** 与原生 **C++ / Go** 运行时，内置 Bearer 鉴权、上传安全校验、批量推理、`/docs` 交互文档及同机快速人脸检测接口（`/api/v1/detect`）。
- **自带 Web 界面与命令行工具**：通过 Streamlit 网页管理原图样本、人工审核选脸与在线识别，也支持 CLI 单图/目录批量识别。
- **多形态灵活部署**：支持 **Docker Compose**（`linux/amd64` 与 `linux/arm64`）、**Python + systemd** 与 **C++/Go + systemd**，并内置面向 **Intel N150（6W / 8 GB）** 等低功耗主机的调优预设。

---

## 🚀 快速开始

> [!NOTE]
> 模型权重（约 416 MiB）不包含在 Git 仓库中。首次使用只需运行一次 `python3 tools/fetch_models.py`，即可自动从 GitHub Releases 下载并校验 SHA-256（需 Python 3.11+）。

### 方式一：本地 Python 运行（Web 界面 / CLI / HTTP API）

前置要求：[uv](https://docs.astral.sh/uv/) 与 Python 3.12+。

```bash
# 1. 克隆仓库并安装锁定依赖
git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git
cd Seiyuu-FaceID
uv sync --locked --extra api --extra web --extra dev

# 2. 自动下载并校验模型包到 models/
python3 tools/fetch_models.py

# 3. 按需启动服务或工具：
uv run streamlit run app.py                                                       # Web 管理与识别界面
uv run uvicorn seiyuu_faceid.api.app:create_app --factory --host 127.0.0.1 --port 8000  # HTTP API + /docs
uv run python tools/recognize.py path/to/photo.jpg                                # CLI 单图识别
uv run python tools/batch_recognize.py path/to/photos                             # CLI 目录批量识别
```

启动 HTTP API 后，访问 `http://127.0.0.1:8000` 可使用内置极简上传测试页，访问 `http://127.0.0.1:8000/docs` 可查看交互式 Swagger 文档。

### 方式二：Docker Compose 一键部署（服务器推荐）

前置要求：Docker Engine 与 Docker Compose v2。

```bash
# 1. 下载模型并准备环境变量文件
python3 tools/fetch_models.py
cp deploy/.env.example .env && chmod 600 .env

# 2. 生成随机 API 密钥并写入 .env
sed -i.bak "s/^SEIYUU_FACEID_API_KEY=.*/SEIYUU_FACEID_API_KEY=$(openssl rand -hex 32)/" .env && rm -f .env.bak

# 3. 拉取镜像、启动服务并确认就绪
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# -> {"status":"ready"}
```

如需**离线/内网服务器部署**、**Intel N150 调优**或**免 Docker 的 systemd 部署**，请直接查看下方的 [部署方案一览](#-部署方案一览)。

---

## 🧠 工作原理

```mermaid
flowchart LR
    A["输入图片\n(JPEG / PNG / WebP)"] --> B["SCRFD 人脸检测\n(det_500m.onnx)"]
    B --> C["质量门控\n(尺寸 ≥ 48px, 清晰度 ≥ 20)"]
    C -->|通过| D["五点关键点对齐\n(112×112)"]
    C -->|不通过| R1["status: review\n(quality_rejected)"]
    D --> E1["AdaFace IR101\n(512 维单位向量)"]
    D --> E2["InsightFace R50\n(512 维单位向量)"]
    E1 --> F["按序拼接并 ÷ √2\n(1024 维)"]
    E2 --> F
    F --> G["StandardScaler +\n逻辑回归分类头"]
    G -->|"p ≥ 0.95"| H["status: recognized\n(身份 + Top-K 候选)"]
    G -->|"p < 0.95"| R2["status: review\n(low_probability + Top-K)"]
```

1. **人脸检测与质量检查**：SCRFD 提取人脸框与五点关键点；过小或模糊的人脸直接标记为 `review`（`quality_rejected`）。
2. **双冻结骨干并行推理**：对齐后的 `112×112` 人脸由 **AdaFace IR101** 与 **InsightFace R50** 并行提取特征（默认配置启用 `runtime.parallel_backbones: true`，每骨干 2 个推理线程）。
3. **特征融合与分类**：两个单位特征按 `(AdaFace, R50)` 顺序拼接并除以 `√2`，经标准化后输入多项逻辑回归分类头。
4. **置信度判定**：输出为内置身份范围内的类别概率。默认接受阈值为 `0.95`：达到阈值返回 `recognized`，否则返回 `review` 并保留排序后的 `candidates`。

> [!IMPORTANT]
> 类别概率仅代表在当前模型内置身份集合内的闭集概率。未知人物与二次元/角色图的拒识能力尚未单独标定，请结合业务场景谨慎使用。

---

## 📊 模型版本与评测基准

### 已训练模型包

| 模型包 | 身份数 | 实际拟合人脸 | 留出测试人脸 | Top-1 准确率 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 默认本地 `models/selected/` 与 CI 固定来源 | 50 | 4,064 | 1,051 | **98.48%**（1,035/1,051） | Top-5 `99.14%`，Macro-F1 `99.10%`（49 个有测试样本的身份）。经历史留出集多轮对比选定。 |
| 已发布 [`models-5cc19e9d5b1a30aa`](docs/MODEL_ACCURACY_20261103.zh-CN.md) | 606 | 49,858 | 8,759 | **99.38%**（8,705/8,759） | 真值来自目录标签，尚未逐张人工核验；使用独立数据集与评测报告。 |

请通过 `GET /v1/model` 与分类头 SHA-256 校验值确认当前加载的模型版本。详细口径与边界请阅读 [606 身份评测报告](docs/MODEL_ACCURACY_20261103.zh-CN.md) 与 [50 身份历史优化报告](docs/CLASSIFIER_OPTIMIZATION.zh-CN.md)。

### 公开数据集与硬件实测

| 评测项目 | 评测范围 | 实测结果 | 详细报告 |
| --- | --- | --- | --- |
| **LFW 人脸验证** | 全部 6,000 对（10 折，双骨干融合特征） | **99.13%** 准确率 | [标准数据集准确率](docs/STANDARD_DATASET_ACCURACY.zh-CN.md) |
| **WIDER FACE 检测** | 全部 3,226 张验证图（SCRFD） | Easy **85.49** / Medium **79.48** / Hard **48.84** AP（×100） | [标准数据集准确率](docs/STANDARD_DATASET_ACCURACY.zh-CN.md) |
| **M4 Pro 运行时对比** | 756 张固定 LFW/WIDER 图，9,072 次计时请求 | 原生 C++/Go 完整识别平均耗时降低 **1.8%–2.7%** | [标准数据集性能](docs/STANDARD_DATASET_BENCHMARK.zh-CN.md) |
| **Intel N150 + 8 GB (Linux)** | 4 核 4 线程 6W 主机 — Python 预设与原生 FTZ/DAZ | Python 省 CPU 预设：**-34.4%** CPU 时间（耗时 +37.9%）；原生 FTZ/DAZ：**约 0.68 秒/请求**，留出集 Top-1 保持 **98.48%** | [N150 硬件报告](docs/N150_BENCHMARK.zh-CN.md) |

---

## 🔌 HTTP API

| 方法 | 路径 | 鉴权 | 用途 |
| --- | --- | :---: | --- |
| `GET` | `/health`、`/ready` | 否 | 进程存活与模型就绪探针 |
| `GET` | `/v1/model` | 是 | 查询当前模型标识、身份列表、默认参数与上传限制 |
| `POST` | `/api/v1/detect` | 是 + 本机/私网 | 同机服务快速检测有无人脸（`has_face`、`face_count`、`faces`） |
| `POST` | `/v1/detect` | 是 | 返回人脸框、检测分数与五点关键点 |
| `POST` | `/v1/recognize` | 是 | 单图人脸检测与身份分类 |
| `POST` | `/v1/recognize/batch` | 是 | 按上传顺序批量分类（单次最多 8 张） |

```bash
# 单图身份识别
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'

# 同机快速人脸存在检测（默认上限 2,000 万像素、超时 5 秒）
curl --fail-with-body 'http://127.0.0.1:8000/api/v1/detect?score_threshold=0.7' \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

- **鉴权**：设置 `SEIYUU_FACEID_API_KEY` 后，所有 `/v1/*` 与 `/api/v1/detect` 接口均要求携带 `Authorization: Bearer <密钥>`。
- **文档与定义**：完整字段、错误码与限制见 [API 文档](docs/API.zh-CN.md)；同机检测提供可导入的 [OpenAPI 定义](docs/detect.openapi.yaml)；Python 版运行时内置 `/docs` 交互文档。

---

## 🚢 部署方案一览

| 部署方式 | 适用场景 | 运行时 | 包含 `/docs` | 部署指南 |
| --- | --- | --- | :---: | --- |
| **Docker Compose** | 标准 Linux 服务器最快上手（支持 `amd64`/`arm64` 与完全离线包） | Python + FastAPI + ORT | 是 | [Docker 与离线部署](docs/DEPLOY_LINUX.zh-CN.md) |
| **Python + systemd** | 无 Docker 的 Debian/Ubuntu 裸机服务 | Python + uv + systemd | 是 | [Python/systemd 部署](docs/DEPLOY_NATIVE_LINUX.zh-CN.md) |
| **C++ / Go + systemd** | Intel N150 等低功耗 x86_64 主机（支持 `--flush-denormals`）或免 Python 运行 | 原生 C++17 + Go + systemd | 否 | [C++/Go 原生部署](docs/NATIVE_CPP_GO.zh-CN.md) |
| **Intel N150 预设** | 4 核 6W 软路由/小主机的 CPU 与延迟调优 | `configs/n150.yaml` / `compose.n150.yaml` | 视运行时而定 | [N150 调优指南](docs/N150.zh-CN.md) |

- **容器镜像**：自动发布至 Docker Hub [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid)（`linux/amd64`、`linux/arm64`）。
- **CI 部署归档**：在 GitHub Actions Artifacts 中提供 `docker`、`python`、`native-linux-amd64` 三类压缩包。
- **模型发布**：含核实训练样本数与 SHA-256 校验文件的模型归档发布在 [GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases)。

### 🤖 让 AI Agent 一键部署（可直接复制提示词）

将以下简短提示词直接发送给你的 AI 编程助手（Antigravity、Claude Code、Codex、Cursor 等）：

```text
请根据本仓库的部署指南（docs/DEPLOY_LINUX.zh-CN.md、docs/DEPLOY_NATIVE_LINUX.zh-CN.md、docs/NATIVE_CPP_GO.zh-CN.md、docs/N150.zh-CN.md）在这台机器上部署 Seiyuu-FaceID：
1. 先检查系统、CPU 架构（uname -m）、内存及 Docker/Compose 或 systemd 可用性，选择最合适的部署方案（默认优先 Docker Compose；若为 Intel N150 等低功耗 x86_64 可选用 N150 预设或原生 C++/Go 版）。
2. 运行 `python3 tools/fetch_models.py` 下载并校验模型，使用 `openssl rand -hex 32` 生成随机 `SEIYUU_FACEID_API_KEY` 写入 `.env`（权限 600，切勿提交或明文打印密钥），并启动服务。
3. 验收 `/ready` 返回 200、携带密钥访问 `/v1/model` 成功、无密钥访问 `/v1/recognize` 返回 401，最后汇报监听地址与运行状态。
```

---

## 🛠️ 训练、评估与开发

历史 50 身份数据池共 5,115 条人脸记录，按 `3,574 / 490 / 1,051` 划分为训练/验证/测试集，最终分类头使用前两部分共 `4,064` 条记录拟合。未分类照片保持无标签状态，角色图不纳入真人身份训练样本。

```bash
# 复现分类头训练（输出到新路径，不覆盖 models/selected/）
uv run --extra training python tools/train_classifier.py --output /tmp/classifier.npz

# 使用冻结特征评估，或从对齐裁剪重新提取评估
uv run python tools/evaluate.py
uv run python tools/evaluate.py --reextract

# 运行单元测试与代码检查
uv run pytest
uv run ruff check .
```

数据目录约定与分类头复现/搜索流程见 [数据说明](data/README.zh-CN.md) 与 [训练指南](training/README.zh-CN.md)。

---

## 📚 文档导航

| 主题 | 文档 |
| --- | --- |
| 完整文档索引 | [docs/README.zh-CN.md](docs/README.zh-CN.md) |
| HTTP API 参考 | [docs/API.zh-CN.md](docs/API.zh-CN.md) · [detect.openapi.yaml](docs/detect.openapi.yaml) |
| 技术架构与识别原理 | [docs/TECHNICAL_ARCHITECTURE.zh-CN.md](docs/TECHNICAL_ARCHITECTURE.zh-CN.md) |
| 部署指南 | [Docker / 离线](docs/DEPLOY_LINUX.zh-CN.md) · [Python/systemd](docs/DEPLOY_NATIVE_LINUX.zh-CN.md) · [C++/Go 原生](docs/NATIVE_CPP_GO.zh-CN.md) · [Intel N150](docs/N150.zh-CN.md) · [CI/CD](docs/CI_CD.zh-CN.md) |
| 模型、数据与训练 | [模型说明](models/README.zh-CN.md) · [数据布局](data/README.zh-CN.md) · [训练指南](training/README.zh-CN.md) |
| 评测与性能报告 | [606 身份评测](docs/MODEL_ACCURACY_20261103.zh-CN.md) · [50 身份对比](docs/CLASSIFIER_OPTIMIZATION.zh-CN.md) · [N150 硬件实测](docs/N150_BENCHMARK.zh-CN.md) · [LFW/WIDER 性能](docs/STANDARD_DATASET_BENCHMARK.zh-CN.md) · [LFW/WIDER 准确率](docs/STANDARD_DATASET_ACCURACY.zh-CN.md) |

---

## 📄 开源许可与上游模型条款

- **项目代码**：采用 [MIT 许可证](LICENSE)。
- **预训练模型权重**：不包含在 Git 中，遵循各自上游许可——**AdaFace** 为 MIT 许可（`models/selected/ADAFACE_LICENSE`），**InsightFace** 预训练权重（`det_500m.onnx`、`w600k_r50.onnx`）仅限**非商业研究用途**。详见 [模型来源与条款](models/README.zh-CN.md)。
