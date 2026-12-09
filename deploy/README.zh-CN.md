# 独立 Linux 部署包操作手册

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

本目录为自包含部署包，内置已校验的模型权重、配置文件与 Docker Compose 编排。启动后，检测、对齐与身份识别**全部在目标机 CPU 本地完成**，不依赖开发机、宿主机 Python、PyPI 或任何外部接口。

**前置要求**：目标服务器已安装 Docker Engine 与 Docker Compose v2，且与镜像 `tano26/seiyuu-faceid` 架构匹配（`linux/amd64` 或 `linux/arm64`）。

---

<a id="启动"></a>

## 1. 快速启动

以下操作均在本目录中执行。

### 校验文件并配置 `.env`

```bash
sha256sum --check SHA256SUMS
cp .env.example .env
chmod 600 .env
```

运行 `openssl rand -hex 32` 生成随机密钥，填入 `.env` 的 `SEIYUU_FACEID_API_KEY=`。默认监听 `0.0.0.0:8000`，可在 `.env` 中按需修改 `FACEID_BIND_ADDRESS` 与 `FACEID_PORT`。

### 启动服务

**标准方式（从 Docker Hub 拉取镜像）：**

```bash
docker compose pull --policy always
docker compose up -d --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
# 预期输出：{"status":"ready"}
```

**完全离线方式（若本包内含 `image.tar`）：**

```bash
docker load --input image.tar
docker compose up -d --pull never --wait --wait-timeout 180
curl --fail http://127.0.0.1:8000/ready
```

**Intel N150 + 8 GB 省 CPU 预设（可选）：**

```bash
docker compose -f compose.yaml -f compose.n150.yaml up -d --wait --wait-timeout 180
```

> [!NOTE]
> - `compose.yaml` 默认关闭自动拉取（`pull_policy: never`），后续重启和重建均无需联网；仅首次安装或升级时运行 `docker compose pull --policy always`。
> - 宿主机与容器均需对 `models/` 和 `configs/default.yaml` 拥有读权限。
> - 若首次加载模型超过 180 秒，请先检查 `docker compose logs faceid` 再调大超时时间。

---

<a id="远程调用"></a>

## 2. 远程调用验证

在调用端使用与服务端 `.env` 一致的密钥：

```bash
export FACEID_URL='http://<服务器IP>:8000'
export FACEID_API_KEY='<你填写的密钥>'

curl --fail-with-body "$FACEID_URL/v1/model" \
  -H "Authorization: Bearer $FACEID_API_KEY"

curl --fail-with-body "$FACEID_URL/v1/recognize" \
  -H "Authorization: Bearer $FACEID_API_KEY" \
  -F 'file=@photo.jpg'
```

请放行对应端口，公网暴露请使用 **HTTPS 反向代理**。完整接口见 [API.zh-CN.md](../docs/API.zh-CN.md)，在线文档位于 `/docs`，上传测试首页默认关闭。

---

<a id="运维"></a>

## 3. 日常运维与迁移

| 操作 | 命令 |
| --- | --- |
| 查看状态 | `docker compose ps` |
| 查看日志 | `docker compose logs --tail 100 faceid` |
| 查看 CPU / 内存 | `docker stats --no-stream` |
| 修改配置 / 替换模型后生效 | `docker compose restart faceid` |
| 修改 `.env` 后生效 | `docker compose up -d --force-recreate` |
| 升级镜像 | 先备份 `.env` 中的镜像版本 → `docker compose pull --policy always && docker compose up -d` |
| 停止服务 | `docker compose down` |

- **容量参考**：纯 CPU 推理、单 Worker，建议从 2 核 4 GiB 起步并在目标机实测（权重磁盘约 417 MiB，运行时内存更高；多人脸图片耗时增加）。
- **Intel N150 预设**：保留 FP32 模型与双骨干并行，每骨干 1 线程并关闭自旋，详见 [N150 指南](../docs/N150.zh-CN.md)。
- **故障恢复**：`unless-stopped` 策略可在崩溃或重启后自动拉起（仅 `unhealthy` 不会触发重启）。
- **备份与条款**：直接备份整个目录即可迁移；请在授权范围内妥善保管本地模型，来源与条款见 `models/selected/MODEL_CARD.md` 与 `manifest.json`。
