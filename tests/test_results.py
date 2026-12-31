"""架空の結果ページで、着順・返還・払戻の読み取りと、買い目のあるレースの結果の取得を確かめる。"""

import gzip
import json
from datetime import datetime, timedelta

import pytest

from zeebra.predictions import save_prediction
from zeebra.results import fetch_result, load_results, parse_raceresult, run_results
from zeebra.schedule import JST


def _boats(combo, sep="-"):
    spans = f'<span class="numberSet1_text">{sep}</span>'.join(
        f'<span class="numberSet1_number is-type{n}">{n}</span>' for n in combo.split("-")
    )
    return f'<div class="numberSet1"><div class="numberSet1_row">{spans}</div></div>'


def _payout(kind, *rows):
    """(組の欄の中身, 払戻金の欄の中身) を並べた1券種分の tbody。末尾に公式ページと同じ空の行を足す。"""
    rows = [*rows, ("&nbsp;", "&nbsp;")]
    first = f'<td rowspan="{len(rows)}">{kind}</td>'
    body = "".join(
        f'<tr class="is-p3-0">{first if i == 0 else ""}<td>{combo}</td>'
        f'<td><span class="is-payout1">{yen}</span></td><td>1</td></tr>'
        for i, (combo, yen) in enumerate(rows)
    )
    return f"<tbody>{body}</tbody>"


def _page(order=(), void=(), payouts=()):
    finish = "".join(
        f'<tbody><tr><td class="is-fs14">{rank}</td><td class="is-fs14">{boat}</td><td>選手</td></tr></tbody>'
        for rank, boat in zip("１２３４５６", order)
    )
    refund = "".join(f'<span class="numberSet1_number is-type{n}">{n}</span>' for n in void)
    return (
        f"<table><thead><tr><th>着</th><th>枠</th></tr></thead>{finish}</table>"
        f"<table><thead><tr><th>勝式</th><th>組番</th></tr></thead>{''.join(payouts)}</table>"
        f"<table><thead><tr><th>返還</th></tr></thead><tbody><tr><td><div>{refund}</div></td></tr></tbody></table>"
    )


PAYOUTS = (
    _payout("3連単", (_boats("4-5-1"), "&yen;12,340")),
    _payout("3連複", (_boats("1-4-5", "="), "&yen;560")),
    _payout("2連単", (_boats("4-5"), "&yen;780")),
    _payout("2連複", (_boats("4-5", "="), "&yen;1,010")),
    _payout(
        "拡連複", *((_boats(c, "="), yen) for c, yen in [("4-5", "&yen;120"), ("1-4", "&yen;130"), ("1-5", "&yen;140")])
    ),
    _payout("単勝", (_boats("4"), "&yen;150")),
    _payout("複勝", (_boats("4"), "&yen;100"), (_boats("5"), "&yen;200")),
)
PAGE = _page(order=(4, 5, 1, 2, 3, 6), payouts=PAYOUTS)


def test_結果ページから3着までの艇番と7券種の払戻金を読む():
    got = parse_raceresult(PAGE)
    assert got["order"] == [4, 5, 1]
    assert got["payouts"] == {
        "3連単": {"4-5-1": 12340},
        "3連複": {"1-4-5": 560},
        "2連単": {"4-5": 780},
        "2連複": {"4-5": 1010},
        "拡連複": {"4-5": 120, "1-4": 130, "1-5": 140},
        "単勝": {"4": 150},
        "複勝": {"4": 100, "5": 200},
    }


def test_返還の欄にある艇番をvoidに読み_返還がなければ空にする():
    assert parse_raceresult(_page(order=(4, 5, 1), void=(6, 3), payouts=PAYOUTS))["void"] == [3, 6]
    assert parse_raceresult(PAGE)["void"] == []


def test_払戻金が1件も読めないページはValueError():
    with pytest.raises(ValueError, match="払戻"):
        parse_raceresult("<p>データがありません。</p>")
    with pytest.raises(ValueError, match="払戻"):
        parse_raceresult(_page(payouts=(_payout("単勝"),)))


def test_特払いと不成立の行は払戻に入れない():
    page = _page(
        order=(4, 5, 1),
        payouts=(_payout("単勝", ("特払い", "&yen;70")), _payout("複勝", ("不成立", "&nbsp;")), *PAYOUTS[:1]),
    )
    assert parse_raceresult(page)["payouts"] == {"3連単": {"4-5-1": 12340}}


def test_fetch_resultは生ページを保存してから読み_行を追記して返す(tmp_path, monkeypatch):
    urls = []
    monkeypatch.setattr("zeebra.odds._get", lambda url: urls.append(url) or PAGE.encode())

    row = fetch_result("20261231", 4, 5, out_dir=tmp_path)

    assert urls == ["https://www.boatrace.jp/owpc/pc/race/raceresult?rno=5&jcd=04&hd=20261231"]
    assert (row["day"], row["venue"], row["no"], row["order"], row["void"]) == ("20261231", 4, 5, [4, 5, 1], [])
    assert row["payouts"]["単勝"] == {"4": 150}
    assert datetime.fromisoformat(row["captured_at"]).tzinfo is not None
    assert [json.loads(line) for line in (tmp_path / "20261231.jsonl").read_text().splitlines()] == [row]
    [raw] = (tmp_path / "raw" / "20261231").iterdir()
    assert raw.name.startswith("04_05_") and raw.name.endswith("_raceresult.html.gz")
    assert gzip.decompress(raw.read_bytes()) == PAGE.encode()


def test_fetch_resultは結果が出ていなければ行を書かず生ページを残す(tmp_path, monkeypatch):
    monkeypatch.setattr("zeebra.odds._get", lambda url: b"<p>not yet</p>")
    with pytest.raises(ValueError):
        fetch_result("20261231", 4, 5, out_dir=tmp_path)
    assert not (tmp_path / "20261231.jsonl").exists()
    assert len(list((tmp_path / "raw" / "20261231").iterdir())) == 1


PICK = {"kind": "2連単", "ticket": "1-2", "yen": 100, "prob": 0.4, "odds": 5.0, "ev": 2.0}


def _predict(directory, venue, deadline="15:00", picks=(PICK,), captured="14:55"):
    save_prediction(
        directory,
        "20261231",
        venue,
        1,
        [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
        list(picks),
        captured_at=f"2026-12-31T{captured}:00+09:00",
        scheduled_deadline=f"2026-12-31T{deadline}:00+09:00",
        page_deadline=deadline,
    )


class Races:
    """偽の時計と、取得した (場, 時刻) を覚える偽の fetch。errors にある場は例外にする。"""

    def __init__(self, tmp_path, start="15:10", errors=None):
        self.tmp_path = tmp_path
        self.time = datetime.fromisoformat(f"2026-12-31T{start}:00+09:00").astimezone(JST)
        self.errors = errors or {}
        self.fetched = []

    def now(self):
        return self.time

    def wait(self, seconds):
        self.time += timedelta(seconds=seconds)

    def fetch(self, day, venue, no, out_dir):
        self.fetched.append((venue, f"{self.time:%H:%M:%S}"))
        if venue in self.errors:
            raise self.errors[venue]
        row = {"day": day, "venue": venue, "no": no, "order": [1, 2, 3], "void": [], "payouts": {}}
        with (out_dir / f"{day}.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def run(self, **kwargs):
        kwargs.setdefault("once", True)
        out = self.tmp_path / "results"
        out.mkdir(exist_ok=True)
        run_results(
            "20261231", self.tmp_path / "predictions", out, now=self.now, wait=self.wait, fetch=self.fetch, **kwargs
        )


class Stop:
    """指定の時刻を過ぎたら立つ停止の合図。"""

    def __init__(self, races, until):
        self.races, self.until = races, until

    def is_set(self):
        return f"{self.races.time:%H:%M}" >= self.until


def test_run_resultsは通知の対象で買い目のあるレースだけを取る(tmp_path, capsys):
    predictions = tmp_path / "predictions"
    _predict(predictions, 1)
    _predict(predictions, 2, picks=())
    _predict(predictions, 3, captured="15:01")  # 締切後に取れた行は通知の対象でない
    races = Races(tmp_path)

    races.run()

    assert [venue for venue, _ in races.fetched] == [1]
    assert capsys.readouterr().out == "result recorded 20261231 v01 1R\n"


def test_run_resultsは締切のwait_minutes分後より前には取らず_過ぎたら取る(tmp_path):
    _predict(tmp_path / "predictions", 1)
    races = Races(tmp_path, start="15:07")

    races.run(once=False, stop=Stop(races, "15:12"))

    assert races.fetched == [(1, "15:10:00")]


def test_run_resultsは結果の行があるレースを取り直さない(tmp_path):
    _predict(tmp_path / "predictions", 1)
    races = Races(tmp_path)
    races.run()
    races.run()  # 再起動
    assert len(races.fetched) == 1


def test_run_resultsは未確定ならretry_minutes分後に取り直し_give_up_minutesを過ぎたら取らない(tmp_path, capsys):
    _predict(tmp_path / "predictions", 1)
    races = Races(tmp_path, errors={1: ValueError("まだ")})

    races.run(once=False, stop=Stop(races, "16:30"), give_up_minutes=25)

    assert [time for _, time in races.fetched] == ["15:10:00", "15:15:00", "15:20:00", "15:25:00"]
    assert capsys.readouterr().out.splitlines()[0] == "result not ready 20261231 v01 1R"


def test_run_resultsは打ち切りなしなら過ぎた日の結果も取る(tmp_path):
    _predict(tmp_path / "predictions", 1)
    races = Races(tmp_path, start="23:00")
    races.run()
    assert races.fetched == []
    races.run(give_up_minutes=None)
    assert [venue for venue, _ in races.fetched] == [1]


def test_run_resultsは1件の取得が例外でも後続のレースを間隔を空けて取る(tmp_path, capsys):
    for venue in (1, 2):
        _predict(tmp_path / "predictions", venue)
    races = Races(tmp_path, errors={1: OSError("timed out")})

    races.run(gap_seconds=2.0)

    assert races.fetched == [(1, "15:10:00"), (2, "15:10:02")]
    assert capsys.readouterr().out.splitlines() == [
        "result error 20261231 v01 1R: timed out",
        "result recorded 20261231 v02 1R",
    ]


def test_run_resultsは停止の合図のあとも取得の間隔を空ける(tmp_path, monkeypatch):
    for venue in (1, 2):
        _predict(tmp_path / "predictions", venue)
    races = Races(tmp_path)
    monkeypatch.setattr("zeebra.results.time.sleep", races.wait)
    races.wait = lambda seconds: None  # 合図が立ったあとの stop.wait はすぐ返る

    races.run(once=False, stop=Stop(races, "00:00"))

    assert races.fetched == [(1, "15:10:00"), (2, "15:10:01")]


def test_load_resultsは同じレースの後の行を返し_壊れた行を飛ばす(tmp_path):
    base = {"venue": 1, "no": 2, "void": [], "payouts": {}}
    rows = [{**base, "order": [1, 2, 3]}, {**base, "order": [2, 1, 3]}]
    text = "".join(json.dumps(row) + "\n" for row in rows) + '{broken\nnull\n{"venue": 1}\n'
    (tmp_path / "20261231.jsonl").write_text(text)
    assert load_results(tmp_path, "20261231") == {(1, 2): rows[1]}
    assert load_results(tmp_path, "20261230") == {}


def test_2連複と拡連複と3連複は_ページが着順どおりに並べていても昇順の組で読む():
    page = _page(
        order=(3, 1, 2),
        payouts=(
            _payout("2連複", (_boats("3-1", "="), "&yen;100")),
            _payout("拡連複", (_boats("3-2", "="), "&yen;110")),
            _payout("3連複", (_boats("3-1-2", "="), "&yen;120")),
            _payout("2連単", (_boats("3-1"), "&yen;130")),
            _payout("3連単", (_boats("3-1-2"), "&yen;140")),
        ),
    )
    assert parse_raceresult(page)["payouts"] == {
        "2連複": {"1-3": 100},
        "拡連複": {"2-3": 110},
        "3連複": {"1-2-3": 120},
        "2連単": {"3-1": 130},
        "3連単": {"3-1-2": 140},
    }


def test_着順の表に艇番の読めない行があっても_払戻と残りの着順を読む():
    got = parse_raceresult(_page(order=(4, "", 1), payouts=PAYOUTS))
    assert got["order"] == [4, 1]
    assert got["payouts"]["単勝"] == {"4": 150}
    assert parse_raceresult(_page(order=(4, "12", 1), payouts=PAYOUTS))["order"] == [4, 1]
