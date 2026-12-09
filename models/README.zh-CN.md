# 模型包与许可条款

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

模型权重（约 416 MiB）不包含在 Git 仓库中，而是通过 [GitHub Releases](https://github.com/AhsokaTano26/Seiyuu-FaceID/releases) 单独分发。推理运行时**不需要**安装 PyTorch 或 scikit-learn。

## 快速获取模型

```bash
# 自动下载并校验固定版本模型包（需 Python 3.11+）
python3 tools/fetch_models.py

# 或在离线环境中直接解压并校验已下载的归档
python3 tools/fetch_models.py --archive /path/to/models.tar.gz
```

## 默认目录结构

```text
models/
├── det_500m.onnx                    # SCRFD 人脸检测器（InsightFace buffalo_sc v0.7）
└── selected/
    ├── adaface_ir101.onnx           # 冻结的 AdaFace IR101 / WebFace12M 骨干
    ├── w600k_r50.onnx               # 冻结的 R50 骨干（InsightFace buffalo_m v0.7）
    ├── classifier.npz               # StandardScaler + 逻辑回归权重与有序身份表
    ├── manifest.json                # 来源 URL 与 SHA-256 校验值（启动时自动验证）
    ├── MODEL_CARD.md                # 模型范围与出处说明
    ├── ADAFACE_LICENSE              # 上游 AdaFace MIT 许可声明
    ├── evaluation.json              # 可选：留出集评测证据
    ├── holdout_scores.npz           # 可选：留出集分数归档
    └── runtime_verification.json    # 可选：ONNX 重新提取一致性验证记录
```

迁移或备份部署目录时，请完整保留 `models/selected/` 下的全部文件。

## 模型组件与预处理规范

| 文件 | 上游来源 | 输入规范 | 输出与后处理 |
| --- | --- | --- | --- |
| `det_500m.onnx` | [InsightFace buffalo_sc v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip) | 最大缩放至 `640×640` | 人脸框、检测置信度、五点关键点 |
| `selected/adaface_ir101.onnx` | [AdaFace 官方权重](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view) / [仓库](https://github.com/mk-minchul/AdaFace) | BGR NCHW `112×112`，`(pixel/255 - 0.5) / 0.5` | 512 维单位特征向量 |
| `selected/w600k_r50.onnx` | [InsightFace buffalo_m v0.7](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) | RGB NCHW `112×112`，`pixel/127.5 - 1` | 512 维特征（运行时 L2 归一化） |
| `selected/classifier.npz` | 本地拟合 | `[AdaFace, R50] / √2`（1024 维） | float32 标准化 + 数值稳定的多项 Softmax 类别概率 |

## 可用模型版本

| 版本 | 身份数 | 说明 |
| --- | ---: | --- |
| 默认本地模型包与 `release/model-source.json` | 50 | CI 与 `tools/fetch_models.py` 默认固定版本 |
| 已发布 `models-5cc19e9d5b1a30aa` | 606 | 独立数据集与发布版，详见 [606 身份评测报告](../docs/MODEL_ACCURACY_20261103.zh-CN.md) |

切换或升级模型版本时，请核对分类头 SHA-256 与 `manifest.json`。

## 上游许可条款

- **项目代码**：采用 MIT 许可证（[LICENSE](../LICENSE)）。
- **AdaFace（`adaface_ir101.onnx`）**：保留上游 MIT 许可声明于 `selected/ADAFACE_LICENSE`。
- **InsightFace（`det_500m.onnx`、`w600k_r50.onnx`）**：代码采用 MIT 许可，但其公开预训练权重受上游政策约束，**仅限非商业研究用途**。本仓库的 MIT 许可不改变上游权重的授权范围。
