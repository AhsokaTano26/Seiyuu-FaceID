# 原生 C++17 + Go 运行时

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

面向现有 FP32 ONNX 模型的免 Python 生产运行时。单个 Go 进程通过 `cgo` 在进程内直接调用 C++17 推理核心：

- **C++17（`native/src/`）**：图像解码、SCRFD 检测、五点对齐、AdaFace IR101 + R50 双骨干并行推理与分类。
- **Go（`native/go/`）**：HTTP 服务、Bearer 鉴权、上传校验、请求排队与 `faceid-bench` 测速工具。
- **Python**：仅在离线导出 `native-model.json` 与一致性校验时使用，服务运行时零 Python 依赖。

## 快速导航

- **编译、导出与部署**：[C++ / Go 原生部署指南](../docs/NATIVE_CPP_GO.zh-CN.md)
- **Linux systemd 上线与回滚**：[systemd 部署章节](../docs/NATIVE_CPP_GO.zh-CN.md#linux-systemd) · [`deploy/seiyuu-faceid.service`](deploy/seiyuu-faceid.service)
- **内部设计**：[原生运行时设计文档](DESIGN.zh-CN.md) · [技术架构文档](../docs/TECHNICAL_ARCHITECTURE.zh-CN.md)
- **实测数据**：[Intel N150 硬件报告](../docs/N150_BENCHMARK.zh-CN.md)

## 当前状态与实测摘要

| 阶段 | 结论摘要 |
| --- | --- |
| **标准 FP32 基线（N150）** | 已通过 Linux 编译、启动、1,051 裁剪图与 12 张原图一致性验证及三组 HTTP 基线。同配置下未观察到可靠提速且峰值 RSS 更高。 |
| **FTZ/DAZ 快速路径（N150）** | 已合入 `native/`，导出时传入 `--flush-denormals` 开启（仅支持 Linux x86_64，默认关闭，macOS ARM 显式拒绝）。实测中位平均耗时 **约 680.8 ms/请求**，历史留出集 Top-1 保持 **98.48%**。已于 2026-10-28 接管 N150 服务，长时与压力验收待完成。 |
| **接口范围** | 提供 `/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch`；**不含** `/docs`、`/redoc` 与上传首页。 |
