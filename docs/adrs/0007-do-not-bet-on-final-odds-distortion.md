---
type: Decision Record
title: 確定オッズの歪み（単勝・複勝）は、買い方にしない
description: 確定オッズで選ぶ買い方は採らず、締切前のオッズで同じ選び方をする買い方も今は採らない。
tags: [買い方]
status: stable
generated:
  by: claude-code/claude-sonnet-5-6
  at: 2027-01-02T18:53:43Z
---

# 背景

票の少ない券種の確定オッズには歪みがある。2連単のオッズから逆算した 1 着の確率と確定オッズで選ぶと、単勝は回収率が 100% を超え、選び方を決めるのに使わなかった複数の期間でも再現した。第三者のサンプルの週でも向きは同じだったが、その週だけでは確かとは言えない。複勝も 100% を超えたが、自分の賭け金がオッズを下げる分を入れていない値である。2連複は確かではない。

その歪みは、締切前には選べない。締切前に「確率 × オッズ」が大きい買い目は、確定までにオッズが大きく下がる。票は締切の直前に多く入る。

単勝と複勝は票が少なく、自分の賭け金でもオッズが下がる。単勝を実際の票数で計算し直すと、賭け金を少し増やしただけで利益が消える。複勝ではこの計算をしていない。

# 決めたこと

確定オッズで選ぶ買い方は採らない。購入は締切の数分前までに行う必要がある（[購入は自動化せず、通知だけにする](0001-notify-only-no-automated-purchase.md)）。

締切前のオッズで同じ選び方をする買い方も、今は採らない。毎日の評価（[買い方は日ごとに積み上げて評価し、回収率の幅が基準以内に収まった時点で判定する](0003-evaluate-betting-rules-day-by-day.md)）の「見積もった期待値が 1 以上の単勝」として、判定が出るまで測り続ける。

# 確かめ方

取得したデータは公開していないので、確かめるには各自が記録したデータが要る。

確定オッズで選ぶ実験は、単勝がブランチ `exp/ev-map` の `experiments/ev_map.py`、2連複と複勝がブランチ `exp/cross-place` の `experiments/cross_place.py` である。`cross_place.py` は締切前のオッズで選んだ場合の表も出す。

```sh
nix develop --command uv run python -m experiments.ev_map <データのディレクトリ> --since <最初の日> --until <最後の日> --split <期間を分ける日>
```

```sh
nix develop --command uv run python -m experiments.cross_place <データのディレクトリ> --since <最初の日> --until <最後の日> --split <期間を分ける日>
```

単勝を締切前に選んだ場合は、ブランチ `exp/final-odds-rules` の `experiments/final_rules.py` で確かめる。`--lead` は締切前モデルの確率と、それを市場の確率に混ぜたもので選ぶ。`--cross` の最後の表は、2連単のオッズから逆算した確率で選ぶ。

```sh
nix develop --command uv run python -m experiments.final_rules <データのディレクトリ> --since <最初の日> --until <最後の日> --lead
```

```sh
nix develop --command uv run python -m experiments.final_rules <データのディレクトリ> --since <最初の日> --until <最後の日> --cross
```

第三者のサンプルでの確認と、自分の賭け金の影響は、ブランチ `exp/ev-map` の `experiments/sample_check.py` で確かめる。サンプルは各自で入手する。

```sh
nix develop --command uv run python -I experiments/sample_check.py <サンプルの data ディレクトリ>
```
