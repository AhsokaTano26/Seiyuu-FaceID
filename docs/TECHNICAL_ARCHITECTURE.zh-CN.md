# Seiyuu-FaceID 技术架构：从照片上传到身份决策

[English](TECHNICAL_ARCHITECTURE.md) | [简体中文](TECHNICAL_ARCHITECTURE.zh-CN.md) | [日本語](TECHNICAL_ARCHITECTURE.ja.md)

系统梳理 **Seiyuu FaceID** 的全链路工程设计——涵盖人脸检测、质量门控、五点对齐、双骨干特征融合、分类头训练以及 C++/Go + FTZ/DAZ 原生运行时。

> [!NOTE]
> 文中全部 11 张架构图均由 [draw_documentation_figures.py](../tools/draw_documentation_figures.py) 自动生成并以可缩放 SVG 嵌入；PNG/PDF 与复现方式见 [图表说明](figures/README.zh-CN.md)。

## 目录

[1. 系统定位](#section-1) · [2. 完整识别链路](#section-2) · [3. SCRFD 检测](#section-3) · [4. 质量与对齐](#section-4) · [5. 双骨干融合](#section-5) · [6. 分类头与阈值](#section-6) · [7. 训练与划分](#section-7) · [8. 性能与 FTZ/DAZ](#section-8) · [9. C++/Go 原生运行时](#section-9) · [10. 一致性与基准](#section-10) · [11. N150 上线](#section-11) · [12. 磁盘与日志](#section-12) · [13. 代码阅读索引](#section-13)

---

<a id="section-1"></a>

## 1. 系统定位

系统围绕单张上传图片依次回答三个解耦问题，**全程在本地 CPU 上运行**（默认本地包为 50 身份，独立发布的 `models-5cc19e9d5b1a30aa` 为 606 身份）：

| 问题 | 负责模块 | 输出 |
| --- | --- | --- |
| 图中哪里有人脸？ | **SCRFD**（`det_500m.onnx`） | 人脸框、检测分数、五点关键点 |
| 什么特征区分身份？ | **AdaFace IR101 + InsightFace R50** | 两段 512 维单位向量 → 1,024 维融合特征 |
| 属于哪位内置声优？ | **StandardScaler + 逻辑回归** | 类别概率、Top-5 候选、`recognized` / `review` |

线上服务仅加载权重、分类头参数与有序身份表，不查询训练原图或向量数据库。新增身份需离线标注、划分并重训分类头。

---

<a id="section-2"></a>

## 2. 完整识别链路

![从上传照片到身份接受或人工复核的完整路径](figures/architecture/recognition_pipeline.svg)

整图只做一次解码与检测，随后逐脸独立判定；未通过质量门控的人脸直接返回 `review`（`quality_rejected`），跳过双骨干推理。入口见 [runtime/pipeline.py](../src/seiyuu_faceid/runtime/pipeline.py) 与 [native/src/faceid.cc](../native/src/faceid.cc)。

---

<a id="section-3"></a>

## 3. SCRFD 人脸检测

`det_500m.onnx`（[InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)）按固定顺序预处理：EXIF 方向修正 → 长边上限 `1920 px` 等比缩放 → 居中补黑边至 `640×640` → BGR→RGB 与 `(pixel - 127.5) / 128` → `NCHW`。

步长 `8 / 16 / 32` 共九组输出解码出候选框与五点，保留 `score ≥ 0.50` 并执行 NMS（`IoU > 0.40`），随后映射回原图坐标：

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

![SCRFD 三尺度输出、解码与 NMS](figures/architecture/scrfd_detector.svg)

`detector_score` 仅衡量“是否为人脸”，不代表身份置信度。实现见 [vision/detector.py](../src/seiyuu_faceid/vision/detector.py)。

---

<a id="section-4"></a>

## 4. 质量检查与五点对齐

### 质量门控（[vision/quality.py](../src/seiyuu_faceid/vision/quality.py)）

需**同时**满足短边 `s ≥ 48 px` 与灰度拉普拉斯方差 `v ≥ 20.0`；返回的综合质量分为：

$$
q=\tfrac12\left[\min\left(1,\frac{s}{2s_{\min}}\right)+\min\left(1,\frac{v}{2v_{\min}}\right)\right]
$$

### 五点对齐（[vision/alignment.py](../src/seiyuu_faceid/vision/alignment.py)）

将双眼、鼻尖与双嘴角通过二维相似变换（`estimateAffinePartial2D(..., LMEDS)` + 双线性插值）映射至标准 `112×112` ArcFace 模板：

$$
\mathbf y \approx sR\mathbf x+\mathbf t
$$

![合成原图五点与标准 ArcFace 112×112 模板](figures/architecture/five_point_alignment.svg)

---

<a id="section-5"></a>

## 5. 双骨干特征融合

| 骨干网络 | 输入通道顺序 | 像素归一化 | 输出 |
| --- | :---: | --- | --- |
| **AdaFace IR101** | BGR | `(pixel / 255 - 0.5) / 0.5` | 512 维 L2 单位向量 $u_A$ |
| **InsightFace R50** | RGB | `pixel / 127.5 - 1` | 512 维 L2 单位向量 $u_R$ |

按固定 `(AdaFace, R50)` 顺序拼接并除以 $\sqrt{2}$ 保持单位范数：

$$
u_A=\frac{a}{\|a\|_2},\qquad u_R=\frac{r}{\|r\|_2},\qquad f=\frac{[u_A;u_R]}{\sqrt2}\in\mathbb R^{1024}
$$

![双骨干色彩通道、512 维特征与 1024 维融合分类](figures/architecture/feature_fusion.svg)

实现见 [vision/recognizer.py](../src/seiyuu_faceid/vision/recognizer.py) 与 [vision/classifier.py](../src/seiyuu_faceid/vision/classifier.py)。

---

<a id="section-6"></a>

## 6. 分类头与判定规则

使用训练阶段冻结的 $(\mu, \sigma)$ 标准化（$x_j = (f_j - \mu_j) / \sigma_j$，Python 与 C++ 保持相同 float64→float32 舍入点），再经线性层与稳定 Softmax 得到类别概率：

$$
z_k=\sum_{j=1}^{1024}W_{k,j}x_j+b_k,\qquad m=\max_k z_k,\qquad p_k=\frac{\exp(z_k-m)}{\sum_i\exp(z_i-m)}
$$

| 情形 | 状态 | `identity` | `candidates` |
| --- | --- | --- | --- |
| 无人脸 | `faces: []` | — | — |
| 质量未通过 | `review`（`quality_rejected`） | `null` | `[]`（跳过双骨干） |
| 最高概率 `< 0.95` | `review`（`low_probability`） | `null` | 保留 Top-K |
| 最高概率 `≥ 0.95` | `recognized` | 首位身份 | 保留 Top-K |

> [!IMPORTANT]
> `0.95` 是闭集分类概率阈值，不构成对未知人物或二次元角色图的开集拒识保证。

---

<a id="section-7"></a>

## 7. 离线训练与来源隔离划分

![离线训练、历史留出评估与原生参数导出](figures/architecture/training_pipeline.svg)

历史 50 身份池（`5,115` 张）按传递来源连通分量划分为 `3,574` 训练 + `490` 验证（合计 **`4,064` 拟合样本**）与 **`1,051` 留出测试**（Top-1 `98.48%`、Top-5 `99.14%`、Macro-F1 `99.10%`）。保留原 `C=1.0, class_weight=balanced` 分类头的详细对比见 [分类头优化记录](CLASSIFIER_OPTIMIZATION.zh-CN.md)。

![5,115 张人脸来源隔离划分](figures/architecture/data_split.svg)

---

<a id="section-8"></a>

## 8. 性能优化与 FTZ/DAZ

端到端 HTTP 耗时可分解为：

$$
T_{\mathrm{HTTP}}\approx T_{\mathrm{transfer+parse}}+T_{\mathrm{queue}}+
T_{\mathrm{decode}}+T_{\mathrm{detect}}+
\sum_{\mathrm{face}}\left(T_{\mathrm{quality}}+
\mathbf1_{\mathrm{quality-passed}}(T_{\mathrm{align}}+T_{\mathrm{backbones}}+T_{\mathrm{classify}})\right)
+T_{\mathrm{response}}
$$

- **双骨干并行**：AdaFace 与 R50 并行读取同一张对齐图（`configs/n150.yaml` 采用每骨干 1 线程、检测器保留 2 线程避免 `0.000183 px` 关键点漂移、关闭 ORT 线程自旋）。
- **FTZ/DAZ 非正规数刷零**：在 Intel N150 上，FP32 非正规数导致 >15× 内核停顿；开启 `--flush-denormals` 后以 RAII 守卫在每次 ORT 构造与 `Model::run` 前后保存/恢复完整 `MXCSR`（仅限 Linux `x86_64`）。

![FTZ/DAZ 浮点状态守卫作用域](figures/architecture/denormal_scope.svg)

---

<a id="section-9"></a>

## 9. C++17 核心 + Go HTTP 原生运行时

单个 Go 进程通过 `cgo`（`include/faceid.h`）调用 C++ 共享库，常驻 3 个 ORT Session，AdaFace 在调用线程、R50 在持久 worker 并行执行，8 个在途槽位（超限 `503 server_busy`）+ 单推理门串行，并在启动时校验全部资产 SHA-256。

![Go HTTP 与 C++ 推理核心分层](figures/architecture/native_runtime.svg)

![调用线程与持久 R50 worker 并行汇合](figures/architecture/inference_parallel.svg)

![8 在途槽位与单推理门请求生命周期](figures/architecture/request_lifecycle.svg)

![启动资产校验与模型 Session 初始化](figures/architecture/model_startup.svg)

---

<a id="section-10"></a>

## 10. 一致性与实测摘要

- **macOS ARM64 一致性**：1,051 裁剪（`98.48%`，最大概率差 `3.58e-7`）与 12 原图 / 14 脸（`2.09e-7`）100% 决策一致。
- **macOS ARM64 HTTP 对比**：C++/Go 较 Python 平均耗时 **85.00 vs 94.13 ms（-9.7%）**，峰值 RSS **1,026.94 vs 1,160.89 MiB（-11.5%）**。
- **公开数据集与 N150**：详见 [标准数据集准确率](STANDARD_DATASET_ACCURACY.zh-CN.md)、[标准数据集性能](STANDARD_DATASET_BENCHMARK.zh-CN.md) 与 [N150 硬件报告](N150_BENCHMARK.zh-CN.md)。

---

<a id="section-11"></a>

## 11. N150 生产上线

2026-10-28 已由经审计的 FTZ/DAZ 原生服务（`seiyuu-faceid.service`）接管 N150 端口 `8000`（正式均值 `~681 ms/请求`，留出 Top-1 保持 `98.48%`，旧容器保留回滚；长时与压力验收待完成）。详见 [C++/Go 原生指南](NATIVE_CPP_GO.zh-CN.md)。

---

<a id="section-12"></a>

## 12. 磁盘、挂载与日志治理

N150 维护阶段清理了第三方容器历史大日志（主盘占用 `100% → 41%`，释放至 `63.78 GiB` 可用），生效 `systemd-journald` 限额（`SystemMaxUse=512M`、`SystemKeepFree=1G`、`RuntimeMaxUse=64M`），并记录了旧容器 `/data` 挂载遮蔽问题（重建旧容器前需先核对 SSD 与机械盘目录）。

---

<a id="section-13"></a>

## 13. 代码阅读索引

| 主题 | 文件与入口 |
| --- | --- |
| Python 端到端主流程 | [runtime/pipeline.py](../src/seiyuu_faceid/runtime/pipeline.py)（`recognize_faces`、`recognize_detection`） |
| 模型实例与预设 | [runtime/engine.py](../src/seiyuu_faceid/runtime/engine.py)、[configs/n150.yaml](../configs/n150.yaml) |
| SCRFD 检测与 NMS | [vision/detector.py](../src/seiyuu_faceid/vision/detector.py) |
| 质量门控与五点对齐 | [vision/quality.py](../src/seiyuu_faceid/vision/quality.py)、[vision/alignment.py](../src/seiyuu_faceid/vision/alignment.py) |
| 双骨干与线性头 | [vision/recognizer.py](../src/seiyuu_faceid/vision/recognizer.py)、[vision/classifier.py](../src/seiyuu_faceid/vision/classifier.py) |
| 接受与复核规则 | [runtime/results.py](../src/seiyuu_faceid/runtime/results.py) |
| 训练与候选搜索 | [tools/train_classifier.py](../tools/train_classifier.py)、[classifier_search.py](../src/seiyuu_faceid/experiments/classifier_search.py) |
| C++ 推理与解码 | [faceid.cc](../native/src/faceid.cc)、[image_decode.cc](../native/src/image_decode.cc) |
| C ABI 与 Go 适配 | [faceid.h](../native/include/faceid.h)、[core/native.go](../native/go/internal/core/native.go) |
| Go HTTP 与上传限流 | [httpapi/server.go](../native/go/internal/httpapi/server.go)、[httpapi/images.go](../native/go/internal/httpapi/images.go) |
| 导出、构建与一致性 | [export_native_model.py](../tools/export_native_model.py)、[core/model.go](../native/go/internal/core/model.go)、[native/build.sh](../native/build.sh)、[validate_native.py](../tools/validate_native.py) |
