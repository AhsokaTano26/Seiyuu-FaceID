# Docker Compose 部署包（CI 交付物）

[English](docker.md) | [简体中文](docker.zh-CN.md) | [日本語](docker.ja.md)

**前置要求**：Docker Engine + Docker Compose v2（`linux/amd64` 或 `linux/arm64`），以及首次下载模型所需的 Python 3.11+。

- `.env.example` 已固定当前提交对应的 Docker Hub 镜像标签（Python API + `/docs`，上传首页默认关闭）。
- 需要原生 C++/Go 快速版请改用 `native-linux-amd64` 交付包。

## 1. 校验归档、获取模型并配置 `.env`

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
cp .env.example .env
chmod 600 .env
```

*（离线获取模型：运行 `python3 tools/fetch_models.py --archive /path/to/models.tar.gz`，或直接拷贝已下载的 `models/` 目录。）*

运行 `openssl rand -hex 32` 生成随机密钥并写入 `.env` 的 `SEIYUU_FACEID_API_KEY=`。

## 2. 拉取镜像并启动

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 预期输出：{"status":"ready"}
```

- **Intel N150 省 CPU 线程预设**（Python 版，不含原生 FTZ/DAZ）：
  ```bash
  docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
  ```
- **完全离线安装**：先在联网机用 `docker save` 导出对应架构镜像，在目标机 `docker load` 导入后执行 `docker compose up -d --pull never --wait --wait-timeout 180`。

完整接口与鉴权说明见 [API 文档](../../docs/API.zh-CN.md)。
