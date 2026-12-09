# 原生 Python 服务部署包（CI 交付物）

[English](python.md) | [简体中文](python.zh-CN.md) | [日本語](python.ja.md)

包含当前提交的 Python 源码、`uv.lock`、配置文件与 `systemd` 模板（不含模型与密钥；模型来源与校验值固定在 `release/model-source.json`）。

**前置要求**：Linux、[uv](https://docs.astral.sh/uv/)、Python 3.13（API 运行时）与 Python 3.11+（首次模型下载）。

## 1. 安装 OpenCV 系统运行库

Debian / Ubuntu 执行：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates libgl1 libglib2.0-0 libgomp1
```

*（其他发行版需安装对应的 OpenGL、GLib 与 OpenMP 运行库，否则 `import cv2` 将失败。）*

## 2. 校验、下载模型并启动

在解压目录中执行：

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
uv sync --locked --no-dev --extra api --python 3.13

export SEIYUU_FACEID_API_KEY='填写自己的随机密钥'
SEIYUU_FACEID_CONFIG=configs/n150.yaml \
  uv run --no-sync uvicorn seiyuu_faceid.api.app:create_app \
  --factory --host 127.0.0.1 --port 8000 --workers 1
```

- **离线获取模型**：运行 `python3 tools/fetch_models.py --archive /path/to/downloaded-models.tar.gz`（或直接拷贝 `models/`）；首次 `uv sync` 需联网。
- **默认能力**：提供 HTTP API 与 `/docs`；`configs/n150.yaml` 保留原模型与阈值，不含 C++ FTZ/DAZ 加速。

## 3. systemd 生产配置

1. 将目录放到 `/opt/seiyuu-faceid`，按 `deploy/seiyuu-faceid.service` 配置 `faceid` 用户（对代码、`models/` 与 `.venv` 具备读权限）。
2. 复制 `deploy/faceid-native.env.example` 到 `/etc/seiyuu-faceid.env`（`root:root`，权限 `0600`）并填写 `SEIYUU_FACEID_API_KEY`。
3. 安装 `deploy/seiyuu-faceid.service` 到 `/etc/systemd/system/`，执行 `daemon-reload` 并 `enable --now`（模板默认关闭上传首页）。

完整接口说明见 [API 文档](../../docs/API.zh-CN.md)。
