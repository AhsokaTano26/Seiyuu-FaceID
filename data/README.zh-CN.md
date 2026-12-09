# 本地数据目录说明

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

私人照片、对齐裁剪人脸、冻结特征与实验记录均由 Git 忽略，全新克隆的仓库中仅保留目录占位文件。

## 目录结构

```text
data/
├── raw/                 # 本地原始照片（与 ../images/ 并列）
├── aligned/             # 人工审核后的 112×112 对齐人脸与准备元数据
├── training/            # 历史 50 身份冻结标签、来源分组、划分索引及 AdaFace+R50 特征
├── review/              # 人工选脸与内容/标签审核记录
├── gallery/             # 评测源照片
├── query/               # 只读批量分类输入目录
├── runtime/
│   └── detections.jsonl # 可重建的人脸检测缓存
└── experiments/         # 本地实验输出（含独立 606 身份训练产物）
```

## 标注与划分规则

- 未分类照片保留无标签状态。
- 角色图/二次元插画不纳入真人身份训练标签，在 `review/` 中保留独立审核状态。
- **历史 50 身份数据池**：共 5,115 条人脸记录，按 **3,574 训练 / 490 验证 / 1,051 测试** 划分，最终部署分类头使用前两部分共 **4,064** 条记录拟合。
- **606 身份发布版**：使用独立数据集与分类头，详见 [606 身份评测报告](../docs/MODEL_ACCURACY_20261103.zh-CN.md)。

## 运行评估

```bash
# 使用 data/training/ 中保存的冻结特征评估
uv run python tools/evaluate.py

# 从对齐裁剪重新提取特征评估（需要 data/aligned/ 中存在对应裁剪图）
uv run python tools/evaluate.py --reextract
```

> [!NOTE]
> 历史本地照片清理已经移除了部分原图与裁剪图，执行 `--reextract` 前请确认所需文件存在。准备新划分或训练新分类头请参见 [训练指南](../training/README.zh-CN.md)。
