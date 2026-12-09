# モデル Release 入力メタデータ

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

CI によるモデル検証および GitHub Release 公開に使用する公開メタデータです。

| ファイル | 用途 |
| --- | --- |
| `model-source.json` | モデル専用アーカイブの URL・SHA-256・許可メンバーのダイジェストとサイズを固定 |
| `training.json` | 実学習（学習+検証）データから書き出した公開集計値（分類器 SHA-256 と人物順に紐付け、テスト除外） |

`models-<digest>` Release の公開は配備 CI を自動起動します（再帰公開なし）。写真・生特徴量・評価データ・API キーは Release 対象外です。詳細は [CI/CD ガイド](../docs/CI_CD.ja.md) と [AGENTS.md](../AGENTS.md) を参照してください。
