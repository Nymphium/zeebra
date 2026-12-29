"""backtest の期間の分け方。"""

from dataclasses import replace

from test_model import simulate

import zeebra.__main__ as main


def test_古い成績が増えても新しい成績が増えても_選定と最終評価の期間は変わらない(monkeypatch, capsys):
    counts = {"241227": 50, "260802": 60, "260803": 20, "261014": 21, "261015": 22, "261226": 23, "261227": 24}
    races, _ = simulate(sum(counts.values()), 1.0, 1.0)
    days = [day for day, n in counts.items() for _ in range(n)]
    monkeypatch.setattr(main, "load", lambda data: [replace(r, day=d) for r, d in zip(races, days, strict=True)])

    main.backtest()

    assert capsys.readouterr().out.splitlines()[0] == (
        "学習 241227〜260802 110レース / 選定 260803〜261014 41レース / 最終評価 261015〜261226 45レース"
    )
