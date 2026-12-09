# Linux 裸机部署指南（Python + systemd，无 Docker）

[English](DEPLOY_NATIVE_LINUX.md) | [简体中文](DEPLOY_NATIVE_LINUX.zh-CN.md) | [日本語](DEPLOY_NATIVE_LINUX.ja.md)

本指南介绍如何在 **Debian / Ubuntu（`amd64`）** 上直接通过 `systemd` 运行 Python FastAPI 服务，无需 Docker。核心模型计算仍由 ONNX Runtime 底层 C++ 引擎执行。

> [!TIP]
> - 需要容器隔离或离线 `.tar.gz` 部署包？见 [Docker 与离线部署](DEPLOY_LINUX.zh-CN.md)。
> - 需要零 Python 依赖与 Intel N150 FTZ/DAZ 加速？见 [C++ / Go 原生部署](NATIVE_CPP_GO.zh-CN.md)。
> - 运行在 Intel N150 + 8 GB 上？建议从 `configs/n150.yaml` 起步，详见 [Intel N150 指南](N150.zh-CN.md)。

---

<a id="安装代码运行时和模型"></a>

## 第一步：安装系统依赖、代码与模型

先按 [uv 官方文档](https://docs.astral.sh/uv/getting-started/installation/) 安装 `uv`，并确保可执行文件位于 `/usr/local/bin/uv`（无需单独安装系统级 Python 3.13，`uv` 会在 `/opt/seiyuu-faceid/.python` 内独立管理）。

### 1. 安装运行库、创建服务用户并拉取代码

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates openssl libgl1 libglib2.0-0 libgomp1

sudo useradd --system --user-group --home-dir /opt/seiyuu-faceid \
  --no-create-home --shell /usr/sbin/nologin faceid

sudo git clone https://github.com/AhsokaTano26/Seiyuu-FaceID.git /opt/seiyuu-faceid
cd /opt/seiyuu-faceid
```

*（如果 `faceid` 用户或 `/opt/seiyuu-faceid` 已存在，跳过创建直接复用即可。）*

### 2. 获取或放置模型权重

可直接运行下载脚本自动拉取并校验固定版本模型（需 Python 3.11+）：

```bash
sudo python3 tools/fetch_models.py
```

或者将已获授权的模型文件手动放置到以下目录结构（保留 `MODEL_CARD.md` 与 `ADAFACE_LICENSE`，切勿复制训练照片、特征或本地密钥；完整清单见 [Linux 部署指南](DEPLOY_LINUX.zh-CN.md#2-生成模型和部署配置包)）：

```text
/opt/seiyuu-faceid/models/
├── det_500m.onnx
└── selected/
    ├── adaface_ir101.onnx
    ├── w600k_r50.onnx
    ├── classifier.npz
    ├── manifest.json
    ├── MODEL_CARD.md
    └── ADAFACE_LICENSE
```

### 3. 安装锁定 API 依赖

```bash
sudo env UV_PYTHON_INSTALL_DIR=/opt/seiyuu-faceid/.python \
  UV_CACHE_DIR=/opt/seiyuu-faceid/.uv-cache \
  UV_LINK_MODE=copy \
  UV_MANAGED_PYTHON=1 \
  UV_PYTHON_DOWNLOADS=automatic \
  /usr/local/bin/uv sync --locked --no-dev --extra api --python 3.13

sudo chown -R faceid:faceid /opt/seiyuu-faceid

# 以服务用户身份冒烟验证导入
sudo -u faceid /opt/seiyuu-faceid/.venv/bin/python -c \
  'import cv2, numpy, onnxruntime; from seiyuu_faceid.api.app import create_app'
```

> [!NOTE]
> 将托管 Python 放在 `/opt/seiyuu-faceid/.python` 并指定 `UV_LINK_MODE=copy`，可确保 `.venv` 完全自包含，不指向仅 `root` 可读的缓存目录。服务运行时直接调用 `.venv`，无需联网或调用 `uv`。详见 [uv 环境变量参考](https://docs.astral.sh/uv/reference/environment/)。

---

<a id="启动服务"></a>

## 第二步：配置并启动 systemd 服务

### 1. 配置密钥文件

```bash
sudo install -m 0600 deploy/faceid-native.env.example /etc/seiyuu-faceid.env
sudoedit /etc/seiyuu-faceid.env
```

使用 `openssl rand -hex 32` 生成随机密钥并填入 `SEIYUU_FACEID_API_KEY=`。

> [!WARNING]
> 若 `SEIYUU_FACEID_API_KEY` 留空，将关闭 API 鉴权。请保持 `/etc/seiyuu-faceid.env` 归属 `root:root` 且权限为 `0600`（由 systemd 读取，`faceid` 用户无需读权限），切勿提交到仓库。

### 2. 安装并启用服务

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/seiyuu-faceid.service
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service

# 确认服务状态与就绪探针
sudo systemctl status seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
# 预期输出：{"status":"ready"}
```

服务默认仅监听 **`127.0.0.1:8000`**（单 Worker，优雅关闭宽限 60 秒，systemd 停止超时 90 秒）。如需远程访问，请前置 HTTPS 反向代理并保持 Bearer 鉴权开启。接口说明见 [API 文档](API.zh-CN.md)。

### 日常运维速查

| 操作 | 命令 |
| --- | --- |
| 实时查看服务日志 | `sudo journalctl -u seiyuu-faceid.service -f` |
| 修改配置或环境变量后重启 | `sudo systemctl restart seiyuu-faceid.service` |
| 升级代码与依赖 | 停止服务 → `git pull` → 重新执行 `uv sync` 与 `chown` → `sudo systemctl start seiyuu-faceid.service` |

---

<a id="在同一主机比较资源"></a>

## 第三步：在同机对比资源占用（可选）

压测前请先停止在线 API 服务，避免两份模型争抢 CPU 与内存：

```bash
sudo systemctl stop seiyuu-faceid.service
cd /opt/seiyuu-faceid

sudo -u faceid env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python tools/benchmark_target.py --config configs/n150.yaml \
  --synthetic --samples 8 --runs 5 --warmups 2 --repeats 2 \
  --output /tmp/n150-native-benchmark.json > /tmp/n150-native-stdout.json

sudo systemctl start seiyuu-faceid.service
```

> [!NOTE]
> - `benchmark_target.py` 不会覆盖已有输出路径，每次重跑请更换 `/tmp/*.json` 文件名。
> - 合成裁剪测速仅测量对齐后的人脸特征提取与分类（无需 API 密钥或训练数据，不包含检测与 HTTP 耗时）。
> - 若与 Docker 方案对比，请在同一主机上使用完全相同的模型、配置、Python/ORT 版本和线程环境变量串行测试；不要用容器总内存直接减去进程 RSS，也不要用本地 macOS 数据推算 Linux/N150 表现。
