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
   - `data/bYYMMDD.lzh` が無ければ公式配布元から1件取得し、各レースの締切5分前に `oddstf` と `odds2tf`（間2秒待機）を取得して `data/odds/YYYYMMDD.jsonl` に追記する。通知するのはこの行だけ。
   - Discord 通知を止める: `uv run python -m zeebra notify off`、戻す: `uv run python -m zeebra notify on`（`record` は動かしたままでよい）。ダッシュボードのサイドバーのスイッチでも切り替えられる。
   - 締切60分前・15分前・2分前のオッズも同時に記録し、それぞれ `data/odds/lead60/`・`data/odds/lead15/`・`data/odds/lead2/` の `YYYYMMDD.jsonl`（生ページは各 `raw/`）に保存する。確定オッズは `data/odds/final/`。
   - 締切前の記録のログには時点が付く（`recorded 20261230 v14 1R -5m`）。`-60m` の `error` は、発売前でオッズ欄がないページでも出る。`-5m` の `error` は取得の失敗として調べる。
   - 別の日や締切何分前かを指定する場合: `uv run python -m zeebra record 20261229 3`
   - 1レースだけ動作確認する場合: `uv run python -m zeebra odds 20261229 24 1`
   - 取得した2ページの生HTMLは、読み取る前に `data/odds/raw/YYYYMMDD/<場2桁>_<レース2桁>_<取得開始のHHMMSS>_<oddstf|odds2tf>.html.gz` へ保存する。
   - オッズを読めないとき（発売前のページにはオッズ欄がない）と、単勝・2連単・2連複のどれかでオッズの逆数の合計が 1.00〜1.47 の外になるときは、JSONL に行を書かず `error` を出力する。そのレースは生ページだけが残る。
   - 公式ページの締切予定（`page_deadline`）が番組表の締切予定（`scheduled_deadline`）より遅く、取得（`captured_at`）がページの締切の5分前より2分以上早かったレースは、その行を残したまま、ページの締切の5分前に取り直す。同じレースの行が複数あるときは、後の行が締切直前の記録。
   - 既記録・締切済みは自動でスキップするため、途中で止まっても同じコマンドで再開できる。早すぎる行しかないレースは再開後に取り直す。
   - 完了条件: 対象日の `data/odds/YYYYMMDD.jsonl` に行が追記されている。

2. **公式の結果ファイルを同期し、日次の ML 精度・EV 評価キャッシュを更新する（翌日以降、毎朝自動実行可）**
   ```sh
   uv run python -m zeebra daily 14 7
   ```
   - 手元にない日（`b*.lzh` / `k*.lzh`）だけ取得し、404（未公開）や一時エラーはスキップする。
   - 評価キャッシュを `data/metrics/`（`daily.jsonl`, `picks.jsonl`, `status.json`）に保存し、ダッシュボード（`uv run python -m streamlit run zeebra/dashboard.py`）で閲覧できる。
   - 完了条件: オッズを記録した日の `data/kYYMMDD.lzh` と `data/bYYMMDD.lzh` が揃い、`data/metrics/status.json` が更新されている。

3. **件数を確認する**
   - 期待値バックテスト（`p * odds > 閾値`）は、目安として **1〜2週間（1,500〜3,000レース以上）** 溜まってから実施する。
   - 完了条件: `data/odds/*.jsonl` の総行数と対象期間が把握できている。

## 前提・注意点

- 確定オッズは `data/odds/final/YYYYMMDD.jsonl`（生ページは `data/odds/final/raw/`）に保存する。`record` は締切前の記録が全部終わってから取る。取れなかったレースの取り直しや過去の日の取得は `uv run python -m zeebra final 20261230`（取得済みのレースは飛ばす）。
- 確定オッズのファイルには、締切が遅れた日の発売中の行も残る。確定の行かどうかは `zeebra/schedule.py` の `is_final`（ページの締切予定の5分後以降に取れた行）で決まる。
- `data/` 以下（`b*.lzh`, `k*.lzh`, `odds/*.jsonl`, `odds/raw/`）は git 管理外。公式データの再配布を避ける。
- `record` は1レースの1時点あたり `boatrace.jp` へ2リクエスト（2秒間隔）送る。締切前の4時点と確定で1日あたり約1,900リクエスト（約190レース × 5時点 × 2ページ）になり、締切前は最大4件を同時に取る。確定オッズは締切前の記録がすべて終わってから取る。取り直すレースはさらに2リクエスト送る。
- 生ページは gzip 後で1ページ約8KB、1レース（2ページ）で約16KB。1日150〜220レース × 5時点で約12〜18MB、1年で約5.5GB 増える。消すと、JSONL に行のないレースのオッズは復元できない。
- モデルや特徴量を選ぶときは学習・選定期間（`train` / `choose`）だけで判断し、最終評価期間（`final`）は最後に一度だけ見る。
