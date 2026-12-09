# 原生运行时架构设计（C++17 + Go）

[English](DESIGN.md) | [简体中文](DESIGN.zh-CN.md) | [日本語](DESIGN.ja.md)

面向 **Intel N150 / 8 GB Linux** 的单进程原生运行时设计文档（Python 保留为参考实现）。单个 Go HTTP 进程通过 `cgo` 在进程内调用 C++17 共享库，常驻 3 个 ONNX Runtime CPU Session（SCRFD、AdaFace IR101、R50），HTTP 推理串行、双骨干并行。含 FTZ/DAZ 的版本已通过目标机一致性与性能验证，并于 2026-10-28 在 N150 上线。

## 1. 接口边界与导出 Schema（`native-model.json` v1）

- **C ABI（`include/faceid.h`）**：负责所有权与错误边界（`faceid_create`、`faceid_destroy`、`faceid_process_encoded`、`faceid_process_bgr`、`faceid_model`、`faceid_free`）。Go 在创建引擎前校验全部 SHA-256；C++ 校验维度/有限性并完成视觉前处理、推理与打分。
- **离线导出（`tools/export_native_model.py`）**：无损转换 `classifier.npz` 至 `models/selected/native-model.json`（不改 ONNX 权重）：
  - `model_id`、`source_assets`、`detector_sha256`、相对 `models` 路径、有序 `class_names`。
  - `head`：float64 `mean`/`scale`、float32 `coefficients`/`intercept`。
  - `runtime`：`intra_op_threads`、`detector_intra_op_threads`、`inter_op_threads`、`parallel_backbones`、`allow_spinning`、`enable_cpu_mem_arena` 及可选严格布尔 `flush_denormals`（默认 `false`，仅 Linux `x86_64`，RAII 保存/恢复 MXCSR 并配置 ORT 线程池）。
  - `detector`、`quality`、`recognition` 与 YAML 默认值一致。
- **标识**：`model_id` 与 Python 相同；Go 将 HTTP `recognition_id` 计算为 `SHA256("native-v1\n" + raw_json_bytes)`。

## 2. HTTP 范围与验证要求

- **路由**：`/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch`（不含 UI 与 Swagger）。
- **限制**：静态 JPEG/PNG/WebP（应用 EXIF、拒绝动图/APNG）、单文件 `10 MiB`、整请求 `81 MiB`、`2,000 万` 像素、单批 `8` 张、在途槽位 `8`、单推理门、排队取消与优雅关闭。
- **验证**：覆盖损坏模型、畸形上传、鉴权、并发、退出所有权、1,051 裁剪 + 原图一致性及目标机独立进程基准。

## 3. 模块分工

1. **Core（`native/src/`、`native/include/`）**：C++ 流水线、C ABI、CMake 构建与 CTest。
2. **HTTP（`native/go/`）**：Go `net/http` 服务、`cgo` 适配、API 行为测试与 `faceid-bench`。
3. **Integration（`native/build.sh`、`tools/`）**：固定依赖构建、模型导出、一致性验证与 Linux systemd 部署。
