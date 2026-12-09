# 原生 C++ / Go 部署包（Linux amd64 CI 交付物）

[English](native.md) | [简体中文](native.zh-CN.md) | [日本語](native.ja.md)

预编译的 **Linux `x86_64`** 运行时（含 `bin/faceid-server`、`lib/` 共享库、许可文件与模型 JSON）。目标机**无需编译、无需 Docker、无需常驻 Python**。

**系统兼容**：基于 Ubuntu 22.04（`glibc 2.35+`）构建，需标准 `libstdc++`、`libgcc`、`libm`、`libpthread`，请勿跨架构使用。仅在首次运行 `fetch_models.py` 时需要 Python 3.11+（也可在其他机器下载后拷贝 `models/`）。

## 1. 校验、下载模型并快速启动

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
export SEIYUU_FACEID_API_KEY='填写自己的随机密钥'
runtime/bin/faceid-server -model models/selected/native-model.json -addr 127.0.0.1:8000
```

- **离线获取模型**：`python3 tools/fetch_models.py --archive /path/to/models.tar.gz`。
- **FTZ/DAZ 与兼容模式**：`native-model.json` 默认启用经 N150 验证的 FTZ/DAZ 快速路径（保留原 FP32 权重与阈值）；如需标准浮点兼容模式，改用 `-model models/selected/native-compatible.json`（保留对应 `.sha256`）。请勿改动相对目录结构。

## 2. systemd 生产部署

1. 将解压目录放到 `/opt/seiyuu-faceid/releases/<version>`，并建立软链 `/opt/seiyuu-faceid/current` 指向它。
2. 创建 `root:root`、权限 `0600` 的 `/etc/seiyuu-faceid/api.env`，写入 `SEIYUU_FACEID_API_KEY=<你的密钥>`。
3. 确认 `8000` 端口未被占用（模板默认监听 `0.0.0.0:8000`），然后安装并启动服务：

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
```

本服务仅提供 HTTP API（不含上传首页与 `/docs`）。完整接口字段见 [API 文档](../../docs/API.zh-CN.md)。
