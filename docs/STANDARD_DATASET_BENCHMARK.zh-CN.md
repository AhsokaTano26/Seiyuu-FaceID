# 标准数据集性能基准报告（LFW 与 WIDER FACE，M4 Pro）

[English](STANDARD_DATASET_BENCHMARK.md) | [简体中文](STANDARD_DATASET_BENCHMARK.zh-CN.md) | [日本語](STANDARD_DATASET_BENCHMARK.ja.md)

**评测日期**：2026-10-28 · **平台**：Apple M4 Pro（14 逻辑核）/ 24 GiB，macOS 26.6.2 ARM64（未启用 FTZ/DAZ）

## 核心结论速览

在 **756 张公开数据集固定样本**、**6 个独立服务进程** 与 **9,072 次计时 HTTP 请求** 中，使用相同 `configs/n150.yaml` 线程配置时，原生 C++/Go 的完整识别平均耗时仅降低 **1.8%–2.7%**、中位峰值 RSS 降低 **3.8%**，仅检测接口提速更明显（**7.9%–14.7%**）。完整识别仍由 ONNX Runtime 双骨干计算主导。

> [!NOTE]
> 本报告测量 macOS ARM（关闭 FTZ/DAZ）下的**耗时、内存与输出一致性**。LFW 全量 6,000 对与 WIDER 全量 AP 见 [标准数据集准确率报告](STANDARD_DATASET_ACCURACY.zh-CN.md)；Intel N150 + FTZ/DAZ 见 [N150 硬件报告](N150_BENCHMARK.zh-CN.md)。

---

## 1. 固定样本与评测协议

- **抽样**：以种子 `20261028-standard-benchmark-v1` 确定性抽样，不按模型结果筛选、不重编码。
  - **LFW**（非 funneled 原图，[镜像](https://huggingface.co/datasets/DerrickUnleashed/LFW/tree/f7571fa9dd5a5c31ab781de5227c6f1b6171c0c5)）：**512 张**（每身份 1 张，`250×250` JPEG；`lfw.tgz` SHA-256 `055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0`）。
  - **WIDER FACE 验证集**（[镜像](https://huggingface.co/datasets/CUHK-CSE/wider_face/tree/833d07e7bf3860f294242312fe95eed0561eeb17/data)）：**244 张**（61 场景各 4 张，宽 `1024 px`、高 `351–2014 px`；`WIDER_val.zip` `f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a`，`wider_face_split.zip` `c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c`）。
- **执行**：双实现各启 3 个新进程（`Python → native → native → Python → Python → native`），单客户端串行回环请求，每阶段 10 次预热（合计 **240 次预热 + 9,072 次计时请求**）。表格展示 **3 进程指标的中位数**（最近秩 P50/P95）。

---

## 2. 完整识别（`/v1/recognize`）

| 数据集 | 实现 | 平均 HTTP | P50 | P95 | 串行吞吐 | CPU / 请求 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LFW（512 张） | Python | 59.91 ms | 54.46 ms | 93.99 ms | 16.69 图/秒 | 100.98 ms |
| LFW（512 张） | C++/Go | **58.82 ms（-1.83%）** | 53.13 ms | 92.11 ms | 17.00 图/秒 | 100.57 ms |
| WIDER（244 张） | Python | 77.39 ms | 58.87 ms | 212.00 ms | 12.92 图/秒 | 130.35 ms |
| WIDER（244 张） | C++/Go | **75.33 ms（-2.67%）** | 55.87 ms | 210.70 ms | 13.27 图/秒 | 128.87 ms |

每轮工作量双实现完全一致：**LFW** 检出 `645` 脸（分类 `579`、质量拦截 `66`、无脸 `1`、单图最多 `9` 脸）；**WIDER** 检出 `1,219` 脸（分类 `363`、质量拦截 `856`、无脸 `14`、单图最多 `105` 脸）。

---

## 3. 仅人脸检测（`/v1/detect`）

| 数据集 | 实现 | 平均 HTTP | P95 | 串行吞吐 | CPU / 请求 |
| --- | --- | ---: | ---: | ---: | ---: |
| LFW | Python | 15.95 ms | 16.57 ms | 62.64 图/秒 | 21.28 ms |
| LFW | C++/Go | **14.69 ms（-7.90%）** | 15.32 ms | 68.02 图/秒 | 20.03 ms |
| WIDER | Python | 19.32 ms | 22.47 ms | 51.72 图/秒 | 25.19 ms |
| WIDER | C++/Go | **16.48 ms（-14.69%）** | 18.68 ms | 60.44 图/秒 | 22.39 ms |

---

## 4. 内存、启动与一致性

| 实现 | 中位峰值 RSS | 3 进程峰值 RSS | 中位启动时间 |
| --- | ---: | --- | ---: |
| Python | 1,012.89 MiB | `1,012.89 / 1,043.66 / 1,002.08` MiB | 796.20 ms |
| C++/Go | **974.42 MiB（-3.80%）** | `891.22 / 989.34 / 974.42` MiB | 466.89 ms |

- **一致性（12/12 轮通过）**：人脸数、框、分数、质量判定、候选序与 `0.95` 接受判定全部一致（最大概率差 `3.58e-7`）。非声优样本中被分类的 942 脸均落入 `review`（0 自动接受，但不证明未知人零误识）。
- **本地证据**：`data/experiments/standard-bench-20261028/`（`manifest.json` SHA-256 `0e83d3bf7850154b18ed0b5373076b225dc05b93a469e6f95b8f2e5ad19d3bde`；`results.json` `76192b483dbb6122a35ce8fb7a4731f4d459e83170c6f2c936b7a5439a22b7db`）。
