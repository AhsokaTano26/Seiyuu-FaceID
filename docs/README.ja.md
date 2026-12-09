# ドキュメントハブ

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

**Seiyuu FaceID** の総合ドキュメント索引です。管理対象のすべての Markdown 文書は **英語（`.md`）**・**簡体字中国語（`.zh-CN.md`）**・**日本語（`.ja.md`）** の 3 言語で同期されており、各ページ上部のリンクから切り替えられます。

> [!NOTE]
> 既定のローカルモデルおよび CI 固定元は **50 人物**、別途公開されている `models-5cc19e9d5b1a30aa` は **606 人物**です。精度指標を確認する際は、モデルの SHA-256 と評価プロトコルを必ず一致させてください。

---

## 🧭 クイックスタート・基本リファレンス

| ドキュメント | 内容 |
| --- | --- |
| [プロジェクト概要](../README.ja.md) | クイックスタート（Python / Docker）、推論パイプライン図、主な特長 |
| [HTTP API リファレンス](API.ja.md) | エンドポイント、アップロード制限、認証、レスポンス形式、エラーコード、Python クライアント |
| [顔検出 OpenAPI 定義](detect.openapi.yaml) | API クライアントへそのまま取り込める独立 OpenAPI YAML |
| [技術アーキテクチャ](TECHNICAL_ARCHITECTURE.ja.md) | 顔検出、5 点アライメント、デュアルバックボーン融合、ランタイム設計の詳細 |
| [ネイティブランタイム概要](../native/README.ja.md) · [設計](../native/DESIGN.ja.md) | C++17 推論コア + Go HTTP サーバーの設計 |

## 🚢 配備・運用ガイド

| ドキュメント | 向いている用途 |
| --- | --- |
| [Docker・オフライン Linux 配備](DEPLOY_LINUX.ja.md) | 標準 Docker Compose 配備、Docker Hub マルチアーチ CI、完全オフライン `.tar.gz` パッケージ |
| [Python + systemd 配備](DEPLOY_NATIVE_LINUX.ja.md) | Docker を使わない Debian / Ubuntu サーバー向け本番配備 |
| [C++ / Go ネイティブ配備](NATIVE_CPP_GO.ja.md) | ビルド、モデル書き出し（`--flush-denormals` 対応）、整合性検証、Python レス運用 |
| [Intel N150 最適化ガイド](N150.ja.md) | 4C/4T 6W 機の CPU・レイテンシ調整、`configs/n150.yaml`、実機ベンチマーク手順 |
| [CI/CD・リリース自動化](CI_CD.ja.md) | GitHub Actions 成果物、Docker イメージタグ、モデル Release トリガー |
| [ローカル配備バンドル手順](../deploy/README.ja.md) | `package_deployment.py` で生成される独立バンドル同梱の運用ガイド |
| CI 配備バンドル手順 | [Docker 版](../deploy/ci/docker.ja.md) · [Python 版](../deploy/ci/python.ja.md) · [C++/Go ネイティブ版](../deploy/ci/native.ja.md) |
| [モデルリリース入力](../release/README.ja.md) | GitHub Releases へ検証済みモデルアーカイブを公開するためのメタデータ |

## 📦 モデル・データ・学習

| ドキュメント | 内容 |
| --- | --- |
| [モデルバンドルと利用条件](../models/README.ja.md) | ディレクトリ構成、ONNX 前処理仕様、SHA-256 検証、上流ライセンス条件 |
| [ローカルデータ構成](../data/README.ja.md) | 原画像、整列済み顔画像、レビュー記録、凍結特徴量・実験出力の構成 |
| [分類器の学習と探索](../training/README.ja.md) | ロジスティック回帰分類器の再現、評価、候補ヘッド比較 |

## 📊 評価・ベンチマーク報告

| 報告 | 対象範囲 |
| --- | --- |
| [606 人物モデル評価](MODEL_ACCURACY_20261103.ja.md) | 606 人物公開版の指標（Top-1 `99.38%`）、チェックサム、ラベル境界 |
| [50 人物分類器の最適化履歴](CLASSIFIER_OPTIMIZATION.ja.md) | 50 人物ヘッド探索（Top-1 `98.48%`）とバックボーン並列化の効果 |
| [Intel N150 実機ベンチマーク](N150_BENCHMARK.ja.md) | 3 系統 HTTP ベースライン、FTZ/DAZ 計測（約 0.68 秒/件）、本番切替記録 |
| [LFW / WIDER FACE 性能比較](STANDARD_DATASET_BENCHMARK.ja.md) | M4 Pro 上の 9,072 リクエストによる Python 対 C++/Go の速度・メモリ比較 |
| [LFW / WIDER FACE 精度評価](STANDARD_DATASET_ACCURACY.ja.md) | LFW 全 6,000 ペア認証（`99.13%`）と WIDER FACE 検証 AP |
| [図表ソースと再現](figures/README.ja.md) | 評価図・アーキテクチャ図の生成スクリプトとデータ |

## 🗂️ 過去の実装計画

作成当時の設計判断を記録した履歴文書です。

- [HTTP API 実装計画（2026-10-21）](superpowers/plans/2026-10-21-http-api.ja.md)
- [サンプル数調査計画（2026-10-21）](superpowers/plans/2026-10-21-sample-size.ja.md)
- [分類器最適化計画（2026-10-27）](superpowers/plans/2026-10-27-classifier-optimization.ja.md)
- [N150 ランタイム計画（2026-10-27）](superpowers/plans/2026-10-27-n150-runtime.ja.md)
- [CI 配備成果物計画（2026-10-28）](superpowers/plans/2026-10-28-ci-deployments.ja.md)

リポジトリ規約とリリース方針は [AGENTS.md](../AGENTS.md) を参照してください。
