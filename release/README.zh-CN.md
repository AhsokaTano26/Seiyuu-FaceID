# 模型 Release 输入元数据

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

本目录存放用于驱动 CI 模型校验与 GitHub Release 发布的公开内容寻址元数据：

| 文件 | 用途 |
| --- | --- |
| `model-source.json` | 固定纯模型归档下载地址、归档 SHA-256 及每个允许成员的摘要与字节数（当前自 `v0.1.0` 引导） |
| `training.json` | 从核实后的实际拟合（训练+验证）样本导出的公开汇总统计，绑定分类头 SHA-256 与内置标签顺序（不含测试集） |

## 模型发布如何触发部署 CI

- 发布 `models-<内容摘要>` Release 会自动触发对应模型与当前 `main` 应用代码的部署 CI（人工发布走 `release.published`，CI 发布走 `tools/publish_models.py --dispatch`）。
- 模型触发的运行仅交付三类部署包与对应镜像标签，不会递归发布新模型；已有版本可通过工作流 `model_tag` 参数重跑。
- **严格排除**：训练照片、样本级标签、原始特征、评测数据、部署代码与 API 密钥绝不发布到模型 Release。

详见 [CI/CD 指南](../docs/CI_CD.zh-CN.md) 与 [项目发布约定](../AGENTS.md)。
