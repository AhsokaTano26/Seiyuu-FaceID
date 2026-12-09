# 標準データセット性能ベンチマーク（LFW・WIDER FACE、M4 Pro）

[English](STANDARD_DATASET_BENCHMARK.md) | [简体中文](STANDARD_DATASET_BENCHMARK.zh-CN.md) | [日本語](STANDARD_DATASET_BENCHMARK.ja.md)

**計測日**：2026-10-28 · **環境**：Apple M4 Pro（14 論理 CPU）/ 24 GiB、macOS 26.6.2 ARM64（FTZ/DAZ オフ）

## 要約

公開データセット固定 **756 枚**（LFW 512 枚 + WIDER 244 枚）、**6 プロセス**、**9,072 計測リクエスト**の比較で、同一 `configs/n150.yaml` 設定における C++/Go の完全識別平均レイテンシ短縮は **1.8%–2.7%**、中央ピーク RSS は **-3.8%** に留まりました（検出のみは **-7.9%〜-14.7%**）。精度報告は [標準データセット精度](STANDARD_DATASET_ACCURACY.ja.md)、N150 実機は [N150 報告](N150_BENCHMARK.ja.md) を参照してください。

---

## 1. 完全識別（`/v1/recognize`）

| データセット | 実装 | 平均 HTTP | P50 | P95 | 直列スループット | CPU / 件 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LFW（512 枚） | Python | 59.91 ms | 54.46 ms | 93.99 ms | 16.69 枚/秒 | 100.98 ms |
| LFW（512 枚） | C++/Go | **58.82 ms（-1.83%）** | 53.13 ms | 92.11 ms | 17.00 枚/秒 | 100.57 ms |
| WIDER（244 枚） | Python | 77.39 ms | 58.87 ms | 212.00 ms | 12.92 枚/秒 | 130.35 ms |
| WIDER（244 枚） | C++/Go | **75.33 ms（-2.67%）** | 55.87 ms | 210.70 ms | 13.27 枚/秒 | 128.87 ms |

---

## 2. 検出のみ（`/v1/detect`）

| データセット | 実装 | 平均 HTTP | P95 | 直列スループット | CPU / 件 |
| --- | --- | ---: | ---: | ---: | ---: |
| LFW | Python | 15.95 ms | 16.57 ms | 62.64 枚/秒 | 21.28 ms |
| LFW | C++/Go | **14.69 ms（-7.90%）** | 15.32 ms | 68.02 枚/秒 | 20.03 ms |
| WIDER | Python | 19.32 ms | 22.47 ms | 51.72 枚/秒 | 25.19 ms |
| WIDER | C++/Go | **16.48 ms（-14.69%）** | 18.68 ms | 60.44 枚/秒 | 22.39 ms |

---

## 3. メモリ・起動・一致性

| 実装 | 中央ピーク RSS | 3 プロセス RSS | 中央起動時間 |
| --- | ---: | --- | ---: |
| Python | 1,012.89 MiB | `1,012.89 / 1,043.66 / 1,002.08` MiB | 796.20 ms |
| C++/Go | **974.42 MiB（-3.80%）** | `891.22 / 989.34 / 974.42` MiB | 466.89 ms |

全 12 回の一致性比較を通過（最大確率差 `3.58e-7`）。証拠：`data/experiments/standard-bench-20261028/`（`manifest.json` `0e83d3bf7850154b18ed0b5373076b225dc05b93a469e6f95b8f2e5ad19d3bde`、`results.json` `76192b483dbb6122a35ce8fb7a4731f4d459e83170c6f2c936b7a5439a22b7db`）。
