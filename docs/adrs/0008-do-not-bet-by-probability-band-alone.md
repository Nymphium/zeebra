---
type: Decision Record
title: 確率の大きさだけで選ぶ買い方は採らない
description: 確率の帯だけで買う組を決める買い方は採らない。
tags: [買い方]
status: stable
generated:
  by: claude-code/claude-sonnet-5-6
  at: 2027-01-02T18:53:43Z
---

# 背景

オッズを見ずに「確率がこの帯の組を全部買う」買い方なら、締切前のオッズが確定までに動く問題を受けない。

しかし、単勝、複勝、2連複、2連単のどれにも、確率の帯だけで決まる組で期待値が 1 以上のものはなかった。1 に最も近いのは 1 号艇が本命のときの複勝と単勝だが、1 には届かない。

# 決めたこと

確率の帯だけで選ぶ買い方は採らない。1 号艇の単勝と複勝は、比べる相手として毎日の評価（[買い方は日ごとに積み上げて評価し、回収率の幅が基準以内に収まった時点で判定する](0003-evaluate-betting-rules-day-by-day.md)）に残す。

# 確かめ方

券種と確率の帯ごとに回収率を出す実験（ブランチ `exp/ev-map` の `experiments/kind_map.py`）を実行する。取得したデータは公開していないので、確かめるには各自が記録したデータが要る。

```sh
nix develop --command uv run python -m experiments.kind_map <データのディレクトリ> --since <最初の日> --until <最後の日> --split <期間を分ける日>
```
