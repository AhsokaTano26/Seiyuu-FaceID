# 文档中心

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

欢迎查阅 **Seiyuu FaceID** 文档。仓库维护的所有 Markdown 文档均同步提供**英文（`.md`）**、**简体中文（`.zh-CN.md`）**与**日文（`.ja.md`）**三个版本，可通过每页顶部的语言栏随时切换。

> [!NOTE]
> 默认本地模型与 CI 固定来源包含 **50 个身份**，单独发布的 `models-5cc19e9d5b1a30aa` 包含 **606 个身份**。阅读指标时请务必核对模型 SHA-256 校验值与对应的评测协议。

---

## 🧭 快速上手与核心参考

| 文档 | 内容简介 |
| --- | --- |
| [项目总览](../README.zh-CN.md) | 3 分钟快速开始（Python / Docker）、识别流水线图与核心特性 |
| [HTTP API 参考](API.zh-CN.md) | 接口契约、上传限制、鉴权、响应格式、错误码与 Python 调用示例 |
| [人脸检测 OpenAPI 定义](detect.openapi.yaml) | 可直接导入 API 客户端的独立 OpenAPI YAML |
| [技术架构详解](TECHNICAL_ARCHITECTURE.zh-CN.md) | 检测、五点对齐、双骨干融合与运行时架构深度解析 |
| [原生运行时入口](../native/README.zh-CN.md) · [设计文档](../native/DESIGN.zh-CN.md) | C++17 推理核心 + Go HTTP 服务架构说明 |

## 🚢 部署与运维指南

| 文档 | 适用场景 |
| --- | --- |
| [Docker 与离线 Linux 部署](DEPLOY_LINUX.zh-CN.md) | 标准 Docker Compose 部署、多架构 Docker Hub CI 发布与完全离线 `.tar.gz` 迁移 |
| [Python + systemd 裸机部署](DEPLOY_NATIVE_LINUX.zh-CN.md) | 不使用 Docker 的 Debian / Ubuntu 生产部署 |
| [C++ / Go 原生部署](NATIVE_CPP_GO.zh-CN.md) | 源码编译、模型导出（含 `--flush-denormals`）、一致性校验与免 Python 服务上线 |
| [Intel N150 调优指南](N150.zh-CN.md) | 4 核 6W 低功耗主机的 CPU/延迟权衡、`configs/n150.yaml` 与目标机压测 |
| [CI/CD 与发布流水线](CI_CD.zh-CN.md) | GitHub Actions 交付归档、Docker 镜像标签与模型 Release 触发方式 |
| [本地部署包说明](../deploy/README.zh-CN.md) | `package_deployment.py` 生成的独立部署包内附操作手册 |
| CI 部署包操作手册 | [Docker 包](../deploy/ci/docker.zh-CN.md) · [Python 包](../deploy/ci/python.zh-CN.md) · [C++/Go 原生包](../deploy/ci/native.zh-CN.md) |
| [模型发布输入](../release/README.zh-CN.md) | 发布 GitHub Release 模型归档所需的元数据说明 |

## 📦 模型、数据与训练

| 文档 | 内容简介 |
| --- | --- |
| [模型包与许可条款](../models/README.zh-CN.md) | 目录结构、ONNX 预处理规范、SHA-256 校验与上游许可限制 |
| [本地数据目录说明](../data/README.zh-CN.md) | 原图、对齐人脸、审核记录、冻结特征与实验产物的目录约定 |
| [分类头训练与优化](../training/README.zh-CN.md) | 复现逻辑回归分类头、评估模型与搜索候选配置 |

## 📊 评测与性能报告

| 报告 | 评测范围 |
| --- | --- |
| [606 身份模型评测](MODEL_ACCURACY_20261103.zh-CN.md) | 606 身份发布版指标（Top-1 `99.38%`）、校验值与目录标签边界说明 |
| [50 身份分类头历史优化](CLASSIFIER_OPTIMIZATION.zh-CN.md) | 50 身份分类头搜索（Top-1 `98.48%`）与双骨干并行加速对比 |
| [Intel N150 硬件实测报告](N150_BENCHMARK.zh-CN.md) | 三组 HTTP 基线、FTZ/DAZ 实测（约 0.68 秒/请求）与生产切换记录 |
| [LFW / WIDER FACE 性能对照](STANDARD_DATASET_BENCHMARK.zh-CN.md) | M4 Pro 上 9,072 次计时请求的 Python vs C++/Go 耗时与内存对比 |
| [LFW / WIDER FACE 准确率评测](STANDARD_DATASET_ACCURACY.zh-CN.md) | LFW 全量 6,000 对验证（`99.13%`）与 WIDER FACE 验证集 AP |
| [文档图表说明](figures/README.zh-CN.md) | 评测与架构图表的数据来源与复现脚本 |

## 🗂️ 历史实施计划

历史计划按原始日期留存，记录当时的架构与实验决策：

- [HTTP API 实施计划（2026-10-21）](superpowers/plans/2026-10-21-http-api.zh-CN.md)
- [样本量实验计划（2026-10-21）](superpowers/plans/2026-10-21-sample-size.zh-CN.md)
- [分类头优化计划（2026-10-27）](superpowers/plans/2026-10-27-classifier-optimization.zh-CN.md)
- [N150 运行时计划（2026-10-27）](superpowers/plans/2026-10-27-n150-runtime.zh-CN.md)
- [CI 部署交付计划（2026-10-28）](superpowers/plans/2026-10-28-ci-deployments.zh-CN.md)

项目文档语言与发布约定见 [AGENTS.md](../AGENTS.md)。
