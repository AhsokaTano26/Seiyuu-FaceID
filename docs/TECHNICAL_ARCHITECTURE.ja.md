# Seiyuu-FaceID 技術アーキテクチャ

[English](TECHNICAL_ARCHITECTURE.md) | [简体中文](TECHNICAL_ARCHITECTURE.zh-CN.md) | [日本語](TECHNICAL_ARCHITECTURE.ja.md)

**Seiyuu FaceID** の顔検出・品質ゲート・5 点アライメント・デュアルバックボーン融合・分類器学習・C++/Go + FTZ/DAZ ネイティブランタイムの全体設計をまとめた技術解説です。全 11 点の図は [draw_documentation_figures.py](../tools/draw_documentation_figures.py) で生成したスケーラブル SVG です（[図表説明](figures/README.ja.md)）。

## 目次

[1. 概要](#section-1) · [2. 認識フロー](#section-2) · [3. SCRFD 検出](#section-3) · [4. 品質と整列](#section-4) · [5. 特徴融合](#section-5) · [6. 分類器としきい値](#section-6) · [7. 学習と分割](#section-7) · [8. 最適化と FTZ/DAZ](#section-8) · [9. C++/Go ランタイム](#section-9) · [10. 一致性と計測](#section-10) · [11. N150 切替](#section-11) · [12. ディスクとログ](#section-12) · [13. コード索引](#section-13)

---

<a id="section-1"></a>

## 1. システム概要

**SCRFD → 品質ゲート → 5 点アライメント → AdaFace IR101 + InsightFace R50 特徴融合 → StandardScaler + ロジスティック回帰 → しきい値判定** をすべてローカル CPU で実行します（既定ローカル 50 人物、公開版 `models-5cc19e9d5b1a30aa` は 606 人物）。

<a id="section-2"></a>

## 2. 認識パイプライン

![アップロードから判定までの全体フロー](figures/architecture/recognition_pipeline.svg)

<a id="section-3"></a>

## 3. SCRFD 顔検出

EXIF 補正 → 長辺 `1920 px` 上限 → `640×640` パディング → RGB 正規化 `(pixel - 127.5) / 128` → 3 スケール（stride `8/16/32`）デコード → スコア `≥ 0.50`・NMS（`IoU > 0.40`）。

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

![SCRFD 検出データフロー](figures/architecture/scrfd_detector.svg)

<a id="section-4"></a>

## 4. 品質ゲートと 5 点アライメント

短辺 `s ≥ 48 px`・鮮明度 `v ≥ 20.0` を両方満たした顔のみ 2 次元相似変換（`estimateAffinePartial2D(..., LMEDS)`）で `112×112` ArcFace テンプレートへ整列します。

$$
q=\tfrac12\left[\min\left(1,\frac{s}{2s_{\min}}\right)+\min\left(1,\frac{v}{2v_{\min}}\right)\right],\qquad \mathbf y \approx sR\mathbf x+\mathbf t
$$

![5 点アライメント幾何](figures/architecture/five_point_alignment.svg)

<a id="section-5"></a>

## 5. デュアルバックボーン特徴融合

AdaFace IR101（BGR）と R50（RGB）の 512 次元単位ベクトルを `(AdaFace, R50)` 順に連結して $\sqrt{2}$ で除算し 1,024 次元特徴とします。

$$
u_A=\frac{a}{\|a\|_2},\qquad u_R=\frac{r}{\|r\|_2},\qquad f=\frac{[u_A;u_R]}{\sqrt2}\in\mathbb R^{1024}
$$

![特徴融合フロー](figures/architecture/feature_fusion.svg)

<a id="section-6"></a>

## 6. 分類器としきい値判定

$$
z_k=\sum_{j=1}^{1024}W_{k,j}x_j+b_k,\qquad m=\max_k z_k,\qquad p_k=\frac{\exp(z_k-m)}{\sum_i\exp(z_i-m)}
$$

既定しきい値 `0.95` 以上で `recognized`、未満は候補一覧付き `review`（閉集合確率であり未知人物棄却の保証ではありません）。

<a id="section-7"></a>

## 7. オフライン学習と分割

![学習とネイティブ書き出し](figures/architecture/training_pipeline.svg)

![5,115 顔のソース分離分割](figures/architecture/data_split.svg)

<a id="section-8"></a>

## 8. 性能最適化と FTZ/DAZ

$$
T_{\mathrm{HTTP}}\approx T_{\mathrm{transfer+parse}}+T_{\mathrm{queue}}+
T_{\mathrm{decode}}+T_{\mathrm{detect}}+
\sum_{\mathrm{face}}\left(T_{\mathrm{quality}}+
\mathbf1_{\mathrm{quality-passed}}(T_{\mathrm{align}}+T_{\mathrm{backbones}}+T_{\mathrm{classify}})\right)
+T_{\mathrm{response}}
$$

Intel N150 では FP32 非正規化数がボトルネックであり、`--flush-denormals` による RAII `MXCSR` ガード（Linux `x86_64` 専用）で大幅な高速化を達成しました。

![FTZ/DAZ スコープ](figures/architecture/denormal_scope.svg)

<a id="section-9"></a>

## 9. C++17 コア + Go HTTP ランタイム

![ネイティブランタイム構成](figures/architecture/native_runtime.svg)

![並列バックボーン合流](figures/architecture/inference_parallel.svg)

![リクエストライフサイクル](figures/architecture/request_lifecycle.svg)

![起動時資産検証](figures/architecture/model_startup.svg)

<a id="section-10"></a>

## 10. 一致性とベンチマーク

詳細は [標準データセット精度](STANDARD_DATASET_ACCURACY.ja.md)・[標準データセット性能](STANDARD_DATASET_BENCHMARK.ja.md)・[N150 実機報告](N150_BENCHMARK.ja.md) を参照してください。

<a id="section-11"></a>

## 11. N150 本番切替

2026-10-28 に FTZ/DAZ ネイティブ版（`seiyuu-faceid.service`）へ切替済み（平均約 `681 ms/件`、Top-1 `98.48%` 維持、長期・負荷試験未完）。手順は [C++/Go 配備ガイド](NATIVE_CPP_GO.ja.md)。

<a id="section-12"></a>

## 12. ストレージとログ設計

N150 保守時に主 SSD のログを整理し（使用率 `100% → 41%`）、`systemd-journald` 上限（`SystemMaxUse=512M` / `SystemKeepFree=1G` / `RuntimeMaxUse=64M`）を適用済み。

<a id="section-13"></a>

## 13. コード索引

| 領域 | ファイル |
| --- | --- |
| Python パイプライン・設定 | [runtime/pipeline.py](../src/seiyuu_faceid/runtime/pipeline.py)、[runtime/engine.py](../src/seiyuu_faceid/runtime/engine.py)、[configs/n150.yaml](../configs/n150.yaml) |
| 検出・品質・整列・融合 | [vision/detector.py](../src/seiyuu_faceid/vision/detector.py)、[vision/quality.py](../src/seiyuu_faceid/vision/quality.py)、[vision/alignment.py](../src/seiyuu_faceid/vision/alignment.py)、[vision/recognizer.py](../src/seiyuu_faceid/vision/recognizer.py)、[vision/classifier.py](../src/seiyuu_faceid/vision/classifier.py) |
| C++ コア・C ABI・Go HTTP | [faceid.cc](../native/src/faceid.cc)、[faceid.h](../native/include/faceid.h)、[core/native.go](../native/go/internal/core/native.go)、[httpapi/server.go](../native/go/internal/httpapi/server.go) |
| 書き出し・ビルド・検証 | [export_native_model.py](../tools/export_native_model.py)、[native/build.sh](../native/build.sh)、[validate_native.py](../tools/validate_native.py) |
