# ネイティブ C++17 + Go ランタイム

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

既存の FP32 ONNX モデルをそのまま動かす Python レス本番ランタイムです。単一の Go プロセスが `cgo` 経由で C++17 推論コアをプロセス内呼び出しします。

- **C++17（`native/src/`）**：画像デコード、SCRFD 検出、5 点アライメント、AdaFace IR101 + R50 並列推論、分類。
- **Go（`native/go/`）**：HTTP サーバー、Bearer 認証、アップロード検証、キュー制御、`faceid-bench` 計測ツール。
- **Python**：`native-model.json` の書き出しと整合性検証のみに使用し、サービス稼働時には不要です。

## クイックリンク

- **ビルド・書き出し・配備**：[C++ / Go ネイティブ配備ガイド](../docs/NATIVE_CPP_GO.ja.md)
- **Linux systemd 導入とロールバック**：[systemd 配備手順](../docs/NATIVE_CPP_GO.ja.md#linux-systemd) · [`deploy/seiyuu-faceid.service`](deploy/seiyuu-faceid.service)
- **内部設計**：[ネイティブランタイム設計](DESIGN.ja.md) · [技術アーキテクチャ](../docs/TECHNICAL_ARCHITECTURE.ja.md)
- **実機ベンチマーク**：[Intel N150 実機報告](../docs/N150_BENCHMARK.ja.md)

## ステータス概要

| 項目 | 要約 |
| --- | --- |
| **標準 FP32 ベースライン（N150）** | Linux ビルド・起動・1,051 切り出し／12 原画像の一致検証および 3 系統 HTTP ベースラインを完了。同設定では Python に対する安定した高速化はなく、ピーク RSS は増加。 |
| **FTZ/DAZ 高速パス（N150）** | `native/` に統合済み。書き出し時に `--flush-denormals` で明示有効化（Linux x86_64 専用、既定オフ、macOS ARM は拒否）。中央平均 **約 680.8 ms/件**、ホールドアウト Top-1 **98.48%** 維持。2026-10-28 に N150 API へ切替済み（長期・負荷試験は未完）。 |
| **API 範囲** | `/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch` を提供。`/docs`・`/redoc`・アップロード UI は含みません。 |
