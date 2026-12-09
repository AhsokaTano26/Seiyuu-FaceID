# ネイティブランタイム設計（C++17 + Go）

[English](DESIGN.md) | [简体中文](DESIGN.zh-CN.md) | [日本語](DESIGN.ja.md)

**Intel N150 / 8 GB Linux** 向け単一プロセス・ネイティブランタイムの設計書です（Python を参照実装として維持）。Go HTTP プロセスが `cgo` で C++17 共有ライブラリを直接呼び出し、3 つの常駐 ORT CPU セッションを保持します（FTZ/DAZ 版は 2026-10-28 に N150 本番稼働済み）。

## 1. インターフェースと `native-model.json`（v1）

- **C ABI（`include/faceid.h`）**：メモリ所有権・エラー境界を提供。Go が起動時に全 SHA-256 を検証し、C++ が検出・整列・並列特徴抽出・分類を実行します。
- **オフライン書き出し（`tools/export_native_model.py`）**：`classifier.npz` を `native-model.json` へ可逆変換（`model_id`、`source_assets`、`detector_sha256`、`models`、`class_names`、`head`、`runtime`［任意厳格 bool `flush_denormals`、Linux `x86_64` 専用 RAII MXCSR ガード］、`detector`、`quality`、`recognition`）。

## 2. HTTP 範囲・検証・モジュール構成

- **ルートと制限**：`/health`、`/ready`、`/v1/model`、`/api/v1/detect`、`/v1/detect`、`/v1/recognize`、`/v1/recognize/batch`（UI/Swagger なし）。静止 JPEG/PNG/WebP（EXIF 反映・APNG 拒否）、10 MiB/ファイル・81 MiB/件・2,000 万画素・8 枚/バッチ・8 スロット・単一推論ゲート。
- **構成**：Core（`native/src/`・`include/`）、HTTP（`native/go/`）、Integration（`native/build.sh`・`tools/`）。
