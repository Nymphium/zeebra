---
type: Decision Record
title: 公式サイトからは間隔を空けて取り、取得したデータは再配布しない
description: 公式サイトへの取得は間隔を空けて行い、取得したデータは git の管理に入れず、再配布しない。
tags: [運用]
status: stable
generated:
  by: claude-code/claude-sonnet-5-6
  at: 2027-01-02T18:53:43Z
---

# 背景

公式サイト（boatrace.jp、mbrace.or.jp）に負荷をかけないようにする必要がある。また、取得したデータは公式サイトの著作物である。

# 決めたこと

- 公式サイトへは、間隔を空けて取りに行く。
- 取得したデータは `data/` に置き、git の管理に入れない。
- データの中身を、コミット、テスト、文書に載せない。

第三者が無料で公開している 1 週間ぶんのサンプルは、確認のために 1 度だけ使った（[確定オッズの歪み（単勝・複勝）は、買い方にしない](0007-do-not-bet-on-final-odds-distortion.md)、[3連単のオッズと締切 1 分前のオッズは記録しない（3連単は見直し中）](0010-do-not-record-trifecta-odds-or-one-minute-snapshot.md)）。利用条件（個人の分析は可、生データの再配布は不可）に従い、サンプルはリポジトリに入れていない。

# しなかったこと

- 応答が遅いときに、遅さを避ける工夫（短い間隔での再試行など）をすること。
- 有料のデータやツールを使うこと。

# 確かめ方

`.gitignore` に `data/` がある。取得の間隔は、オッズの記録（`zeebra/schedule.py`、`zeebra/odds.py`）と成績の取得（`zeebra/daily.py`）のコードにある。
