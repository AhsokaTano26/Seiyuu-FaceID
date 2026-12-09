# Native C++ / Go Deployment Bundle for Linux amd64 (CI Artifact)

[English](native.md) | [简体中文](native.zh-CN.md) | [日本語](native.ja.md)

Pre-built **Linux `x86_64`** runtime (`bin/faceid-server` + `lib/` shared libraries + licenses + exported model JSON). **Zero compilation, zero Docker, and zero resident Python** on the target host.

**Compatibility**: Built on Ubuntu 22.04 (`glibc 2.35+`); requires standard `libstdc++`, `libgcc`, `libm`, and `libpthread`. Do not use on other architectures. Python 3.11+ is only needed once if you run `fetch_models.py` on this machine (or copy `models/` from another machine).

## 1. Verify, Fetch Models & Quick Test

```bash
sha256sum --check SHA256SUMS
python3 tools/fetch_models.py
export SEIYUU_FACEID_API_KEY='replace-with-your-random-key'
runtime/bin/faceid-server -model models/selected/native-model.json -addr 127.0.0.1:8000
```

- **Offline models**: `python3 tools/fetch_models.py --archive /path/to/models.tar.gz`.
- **FTZ/DAZ vs. Compatible mode**: `native-model.json` enables the N150-validated FTZ/DAZ fast path by default (retaining FP32 weights and thresholds). For standard floating-point mode, pass `-model models/selected/native-compatible.json` (keep its `.sha256` sidecar). Preserve relative directory layout.

## 2. Production systemd Setup

1. Extract this bundle into `/opt/seiyuu-faceid/releases/<version>` and point `/opt/seiyuu-faceid/current` to it.
2. Create `/etc/seiyuu-faceid/api.env` (`root:root`, mode `0600`) with `SEIYUU_FACEID_API_KEY=<your-key>`.
3. Ensure port `8000` is free (the template listens on `0.0.0.0:8000`), then enable the service:

```bash
sudo install -m 0644 deploy/seiyuu-faceid.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/seiyuu-faceid.service
sudo systemctl daemon-reload
sudo systemctl enable --now seiyuu-faceid.service
curl --fail http://127.0.0.1:8000/ready
```

This runtime serves the HTTP API only (no upload home page or `/docs`). See [API Documentation](../../docs/API.md) for all endpoints and fields.
