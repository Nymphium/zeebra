---
name: zeebra-workflow
description: zeebra の締切前オッズ記録・結果同期・期待値検証の運用手順
disable-model-invocation: true
---

# zeebra 運用ワークフロー

締切前オッズの記録、公式結果の同期、期待値バックテストの準備を進める手順。

## 手順

1. **当日の締切前オッズを記録する（毎朝、最初の締切前）**
   ```sh
   uv run python -m zeebra record
   ```
   - `data/bYYMMDD.lzh` が無ければ公式配布元から1件取得し、各レースの締切5分前に `oddstf` と `odds2tf`（間2秒待機）を取得して `data/odds/YYYYMMDD.jsonl` に追記する。
   - 別の日や締切何分前かを指定する場合: `uv run python -m zeebra record 20261229 3`
   - 1レースだけ動作確認する場合: `uv run python -m zeebra odds 20261229 24 1`
   - 既記録・締切済みは自動でスキップするため、途中で止まっても同じコマンドで再開できる。
   - 完了条件: 対象日の `data/odds/YYYYMMDD.jsonl` に行が追記されている。

2. **公式の結果ファイルを同期する（翌日以降、数日おきでも可）**
   ```sh
   uv run python -m zeebra fetch 7
   ```
   - 手元にない日（`b*.lzh` / `k*.lzh`）だけ取得する。
   - 完了条件: オッズを記録した日の `data/kYYMMDD.lzh` と `data/bYYMMDD.lzh` が揃っている。

3. **件数を確認する**
   - 期待値バックテスト（`p * odds > 閾値`）は、目安として **1〜2週間（1,500〜3,000レース以上）** 溜まってから実施する。
   - 完了条件: `data/odds/*.jsonl` の総行数と対象期間が把握できている。

## 前提・注意点

- `data/` 以下（`b*.lzh`, `k*.lzh`, `odds/*.jsonl`）は git 管理外。公式データの再配布を避ける。
- `record` は1レースあたり `boatrace.jp` へ2リクエスト（2秒間隔）送る。1日150レース前後で約300リクエストが8:32〜22:54に分散する。
- モデルや特徴量を選ぶときは学習・選定期間（`train` / `choose`）だけで判断し、最終評価期間（`final`）は最後に一度だけ見る。
