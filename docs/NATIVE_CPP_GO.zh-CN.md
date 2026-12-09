# C++ 推理核心 + Go HTTP 原生部署指南

[English](NATIVE_CPP_GO.md) | [简体中文](NATIVE_CPP_GO.zh-CN.md) | [日本語](NATIVE_CPP_GO.ja.md)

零 Python 依赖的生产运行时：单个 Go 进程通过 `cgo` 在进程内直接调用 C++17 推理库，复用完全相同的 FP32 模型（SCRFD、AdaFace IR101、InsightFace R50）与 `0.95` 接受阈值，并支持面向 **Intel N150** 等 Linux x86_64 低功耗 CPU 的 **FTZ/DAZ 非正规数刷零加速**（`--flush-denormals`）。

> [!NOTE]
> - **交付形态**：`bin/faceid-server` + 同级 `lib/` 共享库 + 模型目录（非单文件静态二进制）。
> - **运行时无需 Python 或 Docker**；Python 仅在离线导出 `native-model.json` 与一致性校验时使用。
> - **接口范围**：提供 `/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch`；**不含** `/docs`、`/redoc`、OpenAPI 路由或上传首页。

---

<a id="build"></a>

## 1. 从源码编译与模型导出

支持编译平台：**Linux `x86_64`** 与 **macOS `arm64`**（macOS 产物不能直接在 Linux 上运行）。

**编译环境要求**：C++17 编译器、Make、CMake ≥ 3.20、Go ≥ 1.24、Python ≥ 3.10（SDK 解包）、`curl`、`tar` 与 SHA-256 工具。Debian/Ubuntu 可安装：

```bash
sudo apt-get install -y build-essential cmake curl ca-certificates python3
# 另需安装 Go >= 1.24
```

### 编译原生运行时

```bash
# 完整编译：自动下载并校验 ONNX Runtime 1.29.0、OpenCV 5.0.0、nlohmann/json 3.12.0，
# 编译 C++ 核心与 Go 二进制，运行 CTest 与 Go 测试，输出到 dist/native-runtime/
bash native/build.sh

# 内存紧张的主机（默认 4 并发任务）：
JOBS=2 bash native/build.sh

# 仅修改应用代码后的快速增量编译（跳过 OpenCV）：
bash native/build.sh --app-only
```

> [!NOTE]
> ONNX Runtime 1.29.0 来自微软 [官方 NuGet 包](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.29.0)，固定 SHA-512 校验并由 Python 标准库解包（无需 .NET 或 NuGet CLI）；其余依赖使用 SHA-256 校验，缓存于 `dist/native-deps/downloads/`。

### 导出 `native-model.json`

导出工具会校验原始 ONNX 与分类头哈希，将 `classifier.npz` 无损转为 JSON 并生成 `.sha256` 校验伴随文件（不覆盖已有文件）。

**标准兼容配置（全平台适用）：**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml
```

**FTZ/DAZ 快速配置（推荐用于 Intel N150 / Linux x86_64）：**

```bash
uv run python tools/export_native_model.py --config configs/n150.yaml \
  --flush-denormals --output models/selected/native-n150.json
```

> [!IMPORTANT]
> `--flush-denormals` 在每次 C++ 推理调用前后开启并恢复硬件 FTZ/DAZ 状态（兼容 Go 协程线程调度），保持 FP32 权重与 `0.95` 阈值不变，仅支持具备 FTZ/DAZ 能力的 Linux `x86_64`（macOS ARM 会显式拒绝）。在 1,051 张留出裁剪上所有判定完全一致（Top-1 `98.48%`）。修改 YAML 配置后需重新导出 JSON。

请保持以下相对目录结构：

```text
models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz           # 启动时校验来源哈希，运行期不通过 Python 读取
    ├── native-model.json
    └── native-model.json.sha256
```

启动时 Go 会校验 `.sha256` 文件、原始模型哈希与 `model_id`，任一不匹配立即退出。

---

<a id="startup-and-api"></a>

## 2. 本地启动与压测

```bash
export SEIYUU_FACEID_API_KEY='replace-with-your-key'
dist/native-runtime/bin/faceid-server \
  -model models/selected/native-model.json \
  -addr 127.0.0.1:8000
```

使用 `curl` 或内置免 Python 测速工具 `faceid-bench` 验证：

```bash
curl --fail http://127.0.0.1:8000/ready
curl --fail-with-body http://127.0.0.1:8000/v1/recognize \
  -H "Authorization: Bearer $SEIYUU_FACEID_API_KEY" -F 'file=@photo.jpg'

# 测量 HTTP 平均 / P50 / P95 耗时与服务端平均处理耗时
dist/native-runtime/bin/faceid-bench -url http://127.0.0.1:8000 \
  -image ./photo.jpg -warmups 3 -runs 20
```

### 运行时限制与行为

- **上传限制**：单文件 10 MiB、整请求 81 MiB、单图 2,000 万像素、单批最多 8 张。支持静态 JPEG/PNG/WebP（自动应用 EXIF 方向），拒绝所有 APNG。超过 32 KiB 的 multipart 内容会暂存临时目录并在请求结束后删除。
- **并发与排队**：进程内串行执行推理，最多允许 8 个推理请求处于解析、排队或执行中；超限返回 `503 server_busy`，排队取消返回 `408 request_cancelled`。
- **优雅关闭**：HTTP 优雅关闭等待 90 秒，需待当前原生推理结束后再销毁模型资源。
- **接口契约**：识别字段与 [API 文档](API.zh-CN.md) 保持一致（`model_id` 相同，`recognition_id` 编码了原生实现与完整配置；错误提示文案可能略有差异）。

---

<a id="linux-systemd-部署"></a>
<a id="linux-systemd"></a>

## 3. Linux systemd 生产部署

服务模板 [`native/deploy/seiyuu-faceid.service`](../native/deploy/seiyuu-faceid.service) 启用了 `DynamicUser`、只读文件系统与独立临时目录，默认监听 `0.0.0.0:8000`。

### 1. 准备发布目录与密钥文件

将运行时与模型放在主盘，保证服务用户可读/可执行但不可写：

```text
/opt/seiyuu-faceid/
├── current -> releases/<version>
└── releases/<version>/
    ├── runtime/
    │   ├── bin/faceid-server
    │   ├── lib/...
    │   └── licenses/...
    └── models/
        ├── det_500m.onnx
        └── selected/
            ├── adaface_ir101.onnx
            ├── w600k_r50.onnx
            ├── classifier.npz
            ├── native-model.json          # 如由 native-n150.json 改名而来
            └── native-model.json.sha256   # 改名后请为新文件名重新生成 .sha256
```

创建 `root:root`、权限 `0600` 的 `/etc/seiyuu-faceid/api.env`，写入 `SEIYUU_FACEID_API_KEY=<你的密钥>`，并确认端口 `8000` 未被占用。

### 2. 安装并启动服务

```bash
sudo install -m 0644 native/deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

curl --fail http://127.0.0.1:8000/ready
sudo systemctl status seiyuu-faceid.service
```

### 回滚至旧 Docker 容器

先停用 systemd 服务再恢复旧容器，避免端口冲突：

```bash
sudo systemctl disable --now seiyuu-faceid.service
docker update --restart=unless-stopped <原容器名>
docker start <原容器名>
curl --fail http://127.0.0.1:8000/ready
```

---

<a id="parity-validation"></a>

## 4. 一致性校验与实测摘要

校验 Python 与 C++ 的数值及决策一致性：

```bash
# Linux 使用 .so，macOS 使用 .dylib
uv run --extra api python tools/validate_native.py \
  --library dist/native-runtime/lib/libfaceid_core.so \
  --model models/selected/native-model.json --config configs/n150.yaml \
  --crop-dir /path/to/aligned-112-crops \
  --image-dir /path/to/original-images --encoded --output /tmp/native-parity.json
```

*（说明：检测分数完全打平时，C++ NMS 按逆序索引处理，与 NumPy 不稳定排序存在极少数边界差异；抽样回归验证决策一致而非承诺任意输入按位相等。）*

<a id="local-regression"></a>
<a id="local-http-resources"></a>
<a id="standard-dataset-retest"></a>

### 关键实测汇总

| 环境 / 测试集 | 实测结论 |
| --- | --- |
| **macOS ARM64 一致性（1,051 裁剪 + 12 原图）** | Top-1、Top-5 与 `0.95` 接受判定 100% 一致（**98.48%**，1,035/1,051）。最大特征差 `2.24e-8`，最大概率差 `3.58e-7`。 |
| **macOS ARM64 HTTP 对比（12 原图 × 4 轮，3 进程）** | C++/Go 对比 Python：平均耗时 **85.00 ms vs 94.13 ms（-9.7%）**，P95 **103.15 ms vs 113.83 ms（-9.4%）**，峰值 RSS **1026.94 MiB vs 1160.89 MiB（-11.5%）**。 |
| **M4 Pro LFW / WIDER FACE（756 图，9,072 请求）** | 完整识别平均耗时 **58.82 / 75.33 ms（-1.83% / -2.67%）**；仅检测 **-7.9% / -14.7%**；中位峰值 RSS **-3.8%**。准确率：LFW **99.13%**（6,000 对），WIDER Easy/Med/Hard AP **85.49 / 79.48 / 48.84**（×100）。见 [性能报告](STANDARD_DATASET_BENCHMARK.zh-CN.md) 与 [准确率报告](STANDARD_DATASET_ACCURACY.zh-CN.md)。 |
| **Intel N150 + 8 GB（Linux x86_64）** | 标准基线无可靠提速且峰值 RSS 更高；开启 **FTZ/DAZ（`--flush-denormals`）** 后平均耗时 **约 0.681 秒/请求**，留出 Top-1 保持 **98.48%**，已于 2026-10-28 接管生产（长时与压力验收待完成）。见 [N150 硬件报告](N150_BENCHMARK.zh-CN.md)。 |

更深入的架构与模块设计见 [技术架构指南](TECHNICAL_ARCHITECTURE.zh-CN.md) 与 [原生设计文档](../native/DESIGN.zh-CN.md)。
