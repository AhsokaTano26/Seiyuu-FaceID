# Linux 部署指南（Docker 与离线部署）

[English](DEPLOY_LINUX.md) | [简体中文](DEPLOY_LINUX.zh-CN.md) | [日本語](DEPLOY_LINUX.ja.md)

本指南介绍如何使用 Docker Compose 在任意 Linux 服务器（`amd64` 或 `arm64`）上部署 **Seiyuu FaceID**。检测、对齐与身份识别全程在服务器 CPU 上**完全本地运行**——无需 GPU、无需运行时访问 PyPI，也不依赖开发机或任何外部接口。

> [!TIP]
> **需要其他部署形态？**
> - 不使用 Docker？见 [Python + systemd 裸机部署](DEPLOY_NATIVE_LINUX.zh-CN.md)。
> - 需要免 Python 运行或 Intel N150 快速路径（`--flush-denormals`）？见 [C++ / Go 原生部署](NATIVE_CPP_GO.zh-CN.md)。
> - Intel N150 + 8 GB 调优？见 [Intel N150 指南](N150.zh-CN.md)。

---

## 环境与资源建议

| 项目 | 建议配置 |
| --- | --- |
| **系统与架构** | Linux `x86_64`（`linux/amd64`）或 `aarch64`（`linux/arm64`），可用 `uname -m` 确认 |
| **基础软件** | Docker Engine + Docker Compose v2 |
| **起步规格** | 2 核 CPU、4 GiB 内存（规划起点，最低可用配置需在目标机实测） |
| **磁盘空间** | 模型权重约 417 MiB + 容器镜像空间 |
| **加速卡** | 纯 CPU 推理（服务器 GPU 不会自动启用） |

> [!NOTE]
> 默认配置运行 1 个 Worker，双识别骨干并行各用 2 线程（峰值约占 4 个计算线程）。若服务器为 2 核或有严格 CPU 配额，可尝试设置 `runtime.parallel_backbones: false` 或 `runtime.intra_op_threads: 1`（或直接叠加 `configs/n150.yaml`）后实测对比。

---

## 选择你的部署方式

| 方案 | 适用场景 | 所需材料 |
| --- | --- | --- |
| **方案 A：联网服务器（最快）** | 目标机可直接拉取 Docker Hub 镜像 | 模型配置包（含 `compose.yaml`、`.env.example`） |
| **方案 B：完全离线 / 内网服务器** | 目标机无法访问外网或 Docker Hub | 内含 `image.tar` 的离线 `.tar.gz` 整合包 |

---

<a id="1-通过-github-actions-发布到-docker-hub"></a>

## 第一步：Docker Hub 镜像（CI 自动构建）

多架构镜像（`linux/amd64`、`linux/arm64`）由 `.github/workflows/ci.yml` 自动发布到 [`tano26/seiyuu-faceid`](https://hub.docker.com/r/tano26/seiyuu-faceid)，拉取时 Docker 会自动匹配服务器架构。

若你自行维护 Fork 仓库：

1. 在 GitHub [Actions Secrets](https://github.com/AhsokaTano26/Seiyuu-FaceID/settings/secrets/actions) 添加 `DOCKERHUB_TOKEN`（工作流中登录用户名固定为 `tano26`）。
2. 推送到 `main` 分支（或在 Actions 手动触发 `CI and Docker Hub`）。PR 仅运行代码检查与测试，不推送镜像。

| 触发方式 | 发布的镜像标签 |
| --- | --- |
| 推送到 `main` 或在 `main` 手动运行 | `latest`、`sha-<完整提交SHA>` |
| 推送版本标签（如 `v0.1.0`） | `0.1.0`、`sha-<完整提交SHA>`（**不会**覆盖 `latest`） |

> [!NOTE]
> 镜像严格依据 `uv.lock` 仅安装 API 运行依赖（不含 Streamlit、训练与测试包），且通过白名单排除模型权重、`.env` 与私人数据。模型文件在运行时以只读方式挂载进容器。

---

<a id="2-生成模型和部署配置包"></a>

## 第二步：生成部署包

模型权重不包含在 Git 中，请在持有完整模型的机器上执行打包脚本。打包前确认以下文件齐备：

```text
models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz
    ├── manifest.json
    ├── MODEL_CARD.md
    └── ADAFACE_LICENSE
```

### 方案 A：标准部署包（目标机从 Docker Hub 拉镜像）

打包脚本仅依赖 Python 标准库，会自动校验四个模型文件的 SHA-256 并生成整包 `SHA256SUMS`：

```bash
python3 tools/package_deployment.py \
  --output dist/seiyuu-faceid-deployment

tar -C dist -czf dist/seiyuu-faceid-deployment.tar.gz seiyuu-faceid-deployment
```

### 方案 B：完全离线部署包（内含 `image.tar`）

先在联网机器上拉取并导出与目标机架构一致的镜像（`x86_64` → `linux/amd64`，`aarch64` → `linux/arm64`）：

```bash
docker pull --platform linux/amd64 tano26/seiyuu-faceid:latest
mkdir -p dist
docker image save --output dist/image-linux-amd64.tar tano26/seiyuu-faceid:latest

python3 tools/package_deployment.py \
  --image-tar dist/image-linux-amd64.tar \
  --output dist/seiyuu-faceid-offline

tar -C dist -czf dist/seiyuu-faceid-offline.tar.gz seiyuu-faceid-offline
```

将生成的 `.tar.gz` 传输到目标 Linux 服务器（如使用 `scp`）。

---

<a id="3-在目标-linux-服务器启动"></a>

## 第三步：在目标 Linux 服务器启动

### 1. 解压、校验并配置 `.env`

```bash
tar -xzf seiyuu-faceid-deployment.tar.gz
cd seiyuu-faceid-deployment

# 逐文件核验完整性
sha256sum --check SHA256SUMS

# 创建环境变量文件并收紧权限
cp .env.example .env
chmod 600 .env
```

生成随机 API 密钥并填入 `.env` 中的 `SEIYUU_FACEID_API_KEY=`：

```bash
openssl rand -hex 32
```

常用 `.env` 配置项：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `SEIYUU_FACEID_API_KEY` | *（必填）* | 调用 `/v1/*` 与 `/api/v1/detect` 所需的 Bearer 密钥 |
| `FACEID_IMAGE` | `tano26/seiyuu-faceid:latest` | 生产环境建议固定为版本号或 `sha-<提交SHA>` 标签 |
| `FACEID_BIND_ADDRESS` | `0.0.0.0` | 若前置 Nginx / Caddy HTTPS 反代，建议改为 `127.0.0.1` |
| `FACEID_PORT` | `8000` | 宿主机监听端口 |

### 2. 启动并验证就绪

**联网服务器（方案 A）：**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 预期输出：{"status":"ready"}
```

**离线服务器（方案 B，含 `image.tar`）：**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 预期输出：{"status":"ready"}
```

**Intel N150 + 8 GB 省 CPU 预设（可选）：**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!IMPORTANT]
> - `compose.yaml` 默认设置 `pull_policy: never`，后续重启与重建均完全离线；仅在首次安装或升级时显式运行 `docker compose pull --policy always`。
> - 容器内 UID `10001` 需要对 `models/` 和 `configs/default.yaml` 有读权限。使用 `package_deployment.py` 会自动设置正确权限；若手动拷贝，请保留文件 `0644` 与目录 `0755` 权限。

### 3. 从其他设备远程调用验证

```bash
export FACEID_URL='http://<服务器IP>:8000'
export FACEID_API_KEY='<你填写的密钥>'

# 查看已加载模型与身份数
curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

# 测试单图识别
curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

请确保服务器防火墙或云安全组放行所选端口；公网访问请务必通过 **HTTPS 反向代理** 暴露。完整请求与响应格式见 [API 文档](API.zh-CN.md)。

---

<a id="4-检查和维护"></a>

## 第四步：日常运维与排障

### 常用运维命令速查

| 操作 | 命令 |
| --- | --- |
| 查看容器运行状态 | `docker compose ps` |
| 查看最近 100 行日志 | `docker compose logs --tail 100 faceid` |
| 查看实时 CPU 与内存占用 | `docker stats --no-stream` |
| 修改 `configs/*.yaml` 或替换模型后生效 | `docker compose restart faceid` |
| 修改 `.env` 后生效 | `docker compose up -d --force-recreate` |
| 升级到新镜像 | `docker compose pull --policy always && docker compose up -d` |
| 停止并移除容器 | `docker compose down` |

### 上线验收清单

正式接入前建议逐项确认：

- [ ] `GET /ready` 返回 `{"status":"ready"}`
- [ ] 携带密钥请求 `GET /v1/model` 返回预期的 `model_id` 与 `class_count`
- [ ] `POST /v1/recognize` 对已知人物测试图返回正确识别结果
- [ ] 不携带密钥请求 `POST /v1/recognize` 返回 HTTP `401`
- [ ] 执行 `docker compose restart faceid` 后服务正常恢复
- [ ] 记录实测内存与延迟，决定是否调整线程数或扩容

> [!NOTE]
> - `restart: unless-stopped` 可在进程崩溃或宿主机重启后自动拉起容器，但仅健康检查变为 `unhealthy` 不会自动触发重启。
> - 备份整个部署目录（含 `.env` 与 `models/`）即可完整迁移到新服务器。
> - 磁盘模型约 417 MiB，不等同于运行时内存；增加 Uvicorn Worker 会成倍增加模型内存占用。

### 参考资料

- [uv Docker 集成](https://docs.astral.sh/uv/guides/integration/docker/) · [Actions 多仓库镜像发布](https://docs.docker.com/build/ci/github-actions/push-multi-registries/) · [Compose 环境变量插值](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/) · [Compose 服务配置参考](https://docs.docker.com/reference/compose-file/services/)
