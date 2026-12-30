"""番組表の締切予定から、締切前のオッズ取得スケジュールを検証する。"""

import json
from datetime import datetime, timedelta, timezone

from zeebra.ev import load_odds
from zeebra.odds import save_snapshot
from zeebra.schedule import ScheduledRace, is_final, parse_schedule, recorded_keys, run_final, run_schedule

JST = timezone(timedelta(hours=9))

PROGRAM = """STARTB
24BBGN
　１Ｒ  予選                  Ｈ１２００ｍ  電話投票締切予定１５：１７
　２Ｒ  予選                  Ｈ１２００ｍ  電話投票締切予定１５：４５
24BEND
02BBGN
　１Ｒ  予選                  Ｈ１２００ｍ  電話投票締切予定１０：３０
02BEND
"""


def test_番組表から締切時刻を時刻順に抽出する():
    races = parse_schedule(PROGRAM, "20261229")
    assert races == [
        ScheduledRace("20261229", 2, 1, datetime(2026, 12, 29, 10, 30, tzinfo=JST)),
        ScheduledRace("20261229", 24, 1, datetime(2026, 12, 29, 15, 17, tzinfo=JST)),
        ScheduledRace("20261229", 24, 2, datetime(2026, 12, 29, 15, 45, tzinfo=JST)),
    ]


def test_締切前の時刻まで待機して対象レースを順に記録する(tmp_path):
    races = parse_schedule(PROGRAM, "20261229")
    clock = [datetime(2026, 12, 29, 15, 10, tzinfo=JST)]
    slept = []
    fetched = []

    def fake_sleep(seconds):
        slept.append(seconds)
        clock[0] += timedelta(seconds=seconds)

    def fake_fetch(day, venue, no, out_dir, scheduled_deadline=None):
        fetched.append((day, venue, no))
        return save_snapshot(
            out_dir,
            day,
            venue,
            no,
            {"単勝": {"1": 1.5}},
            captured_at=clock[0].isoformat(),
            scheduled_deadline=scheduled_deadline,
        )

    run_schedule(
        races,
        out_dir=tmp_path,
        lead_minutes=5,
        gap_seconds=1.0,
        now=lambda: clock[0],
        sleep=fake_sleep,
        fetch=fake_fetch,
    )
    assert fetched == [("20261229", 24, 1), ("20261229", 24, 2)]
    assert slept == [120.0, 1680.0]  # 15:12 まで待機 → 15:40 まで待機
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_締切60分前の記録はその時刻に取り_出力に時点が入る(tmp_path, capsys):
    recorder = Recorder(tmp_path, datetime(2026, 12, 29, 9, 0, tzinfo=JST), {})
    races = parse_schedule(PROGRAM, "20261229")[:1]
    run_schedule(races, out_dir=tmp_path, lead_minutes=60, now=recorder.now, sleep=recorder.sleep, fetch=recorder.fetch)
    assert recorder.fetched == [(2, 1, "09:30")]
    assert capsys.readouterr().out.splitlines() == ["recorded 20261229 v02 1R -60m"]


def test_記録済みレースをスキップして再開できる(tmp_path):
    races = parse_schedule(PROGRAM, "20261229")
    save_snapshot(tmp_path, "20261229", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:12:00+09:00")
    clock = [datetime(2026, 12, 29, 15, 10, tzinfo=JST)]
    fetched = []

    def fake_sleep(seconds):
        clock[0] += timedelta(seconds=seconds)

    def fake_fetch(day, venue, no, out_dir, scheduled_deadline=None):
        fetched.append((day, venue, no))
        return save_snapshot(out_dir, day, venue, no, {"単勝": {"1": 1.5}}, captured_at=clock[0].isoformat())

    run_schedule(races, out_dir=tmp_path, lead_minutes=5, now=lambda: clock[0], sleep=fake_sleep, fetch=fake_fetch)
    assert fetched == [("20261229", 24, 2)]


def test_壊れたJSONL行があっても記録済みレースをスキップできる(tmp_path):
    save_snapshot(tmp_path, "20261229", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:12:00+09:00")
    with (tmp_path / "20261229.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"venue": 24, "no": 2, broken')
    assert recorded_keys(tmp_path, "20261229") == {(24, 1)}


def test_取得エラーが起きても後続レースを継続する(tmp_path):
    races = parse_schedule(PROGRAM, "20261229")
    clock = [datetime(2026, 12, 29, 15, 12, tzinfo=JST)]
    fetched = []

    def fake_sleep(seconds):
        clock[0] += timedelta(seconds=seconds)

    def fake_fetch(day, venue, no, out_dir, scheduled_deadline=None):
        if (venue, no) == (24, 1):
            raise RuntimeError("incomplete read")
        fetched.append((day, venue, no))
        return save_snapshot(out_dir, day, venue, no, {"単勝": {"1": 1.5}}, captured_at=clock[0].isoformat())

    run_schedule(races, out_dir=tmp_path, lead_minutes=5, now=lambda: clock[0], sleep=fake_sleep, fetch=fake_fetch)
    assert fetched == [("20261229", 24, 2)]


class Recorder:
    """時計を進める sleep、ページの締切予定つきの行を保存して返す fetch、呼ばれた通知の控えをまとめた代役。"""

    def __init__(self, out_dir, start, page_deadlines):
        self.out_dir, self.clock, self.page_deadlines = out_dir, start, page_deadlines
        self.fetched, self.notified = [], []

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += timedelta(seconds=seconds)

    def fetch(self, day, venue, no, out_dir, scheduled_deadline=None):
        self.fetched.append((venue, no, f"{self.clock:%H:%M}"))
        page_deadline = self.page_deadlines.get((venue, no))
        if isinstance(page_deadline, Exception):
            raise page_deadline
        return save_snapshot(
            out_dir,
            day,
            venue,
            no,
            {"単勝": {"1": 1.5}},
            captured_at=self.clock.isoformat(),
            scheduled_deadline=scheduled_deadline,
            page_deadline=page_deadline,
        )

    def on_odds(self, day, venue, no, odds, scheduled_deadline, page_deadline):
        self.notified.append((day, venue, no, odds, scheduled_deadline, page_deadline))

    def run(self, races, on_odds=None):
        run_schedule(
            races,
            out_dir=self.out_dir,
            lead_minutes=5,
            now=self.now,
            sleep=self.sleep,
            fetch=self.fetch,
            on_odds=on_odds or self.on_odds,
        )

    def rows(self):
        return [json.loads(line) for line in (self.out_dir / "20261229.jsonl").read_text().splitlines()]


def at(hour, minute):
    return datetime(2026, 12, 29, hour, minute, tzinfo=JST)


def test_ページの締切が番組表より遅いレースは早すぎる行を残してページの締切前に取り直す(tmp_path):
    # 2026-12-26 の大村と同じずれ: 1R は番組表 15:17 に対してページが 16:28。2R は一致
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): "16:28", (24, 2): "15:45"})
    recorder.run(parse_schedule(PROGRAM, "20261229"))
    assert recorder.fetched == [(24, 1, "15:12"), (24, 2, "15:40"), (24, 1, "16:23")]
    assert [f"{row['no']}R {row['captured_at'][11:16]}" for row in recorder.rows()] == [
        "1R 15:12",
        "2R 15:40",
        "1R 16:23",
    ]
    assert recorder.notified == [
        ("20261229", 24, 2, {"単勝": {"1": 1.5}}, "2026-12-29T15:45:00+09:00", "15:45"),
        ("20261229", 24, 1, {"単勝": {"1": 1.5}}, "2026-12-29T15:17:00+09:00", "16:28"),
    ]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_早すぎる行しかないレースは再起動後にページの締切前に取り直す(tmp_path):
    early = {"scheduled_deadline": "2026-12-29T15:17:00+09:00", "page_deadline": "16:28"}
    save_snapshot(tmp_path, "20261229", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:12:03+09:00", **early)
    save_snapshot(tmp_path, "20261229", 24, 2, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:40:03+09:00")
    assert recorded_keys(tmp_path, "20261229") == {(24, 2)}
    # 番組表の締切 15:17 を過ぎてから再起動しても、ページの締切 16:28 の5分前に取る
    recorder = Recorder(tmp_path, at(15, 50), {(24, 1): "16:28"})
    recorder.run(parse_schedule(PROGRAM, "20261229"))
    assert recorder.fetched == [(24, 1, "16:23")]
    assert [n[1:3] for n in recorder.notified] == [(24, 1)]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_ページの締切が番組表より遅くなければ早く取った行も記録済みとして扱う(tmp_path):
    # 締切15分前に取る設定で 15:30 に取った行。ページの締切は番組表と同じ 15:45
    same = {"scheduled_deadline": "2026-12-29T15:45:00+09:00", "page_deadline": "15:45"}
    save_snapshot(tmp_path, "20261229", 24, 2, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:30:03+09:00", **same)
    assert recorded_keys(tmp_path, "20261229", lead_minutes=5) == {(24, 2)}


def test_ページの締切の5分前より2分以上早い記録だけを取り直す(tmp_path):
    # 15:12 に取った記録は、ページの締切が 15:18（5分前は 15:13）なら1分早いだけ、15:19（同 15:14）なら2分早い
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): "15:18", (24, 2): "15:45"})
    recorder.run(parse_schedule(PROGRAM, "20261229"))
    assert recorder.fetched == [(24, 1, "15:12"), (24, 2, "15:40")]
    assert [n[1:3] for n in recorder.notified] == [(24, 1), (24, 2)]

    other = tmp_path / "two-minutes"
    recorder = Recorder(other, at(15, 10), {(24, 1): "15:19", (24, 2): "15:45"})
    recorder.run(parse_schedule(PROGRAM, "20261229"))
    assert recorder.fetched == [(24, 1, "15:12"), (24, 1, "15:14"), (24, 2, "15:40")]
    assert [n[1:3] for n in recorder.notified] == [(24, 1), (24, 2)]


def test_ページの締切を過ぎてから取れた記録は保存するが通知しない(tmp_path):
    # 1R はページの締切が番組表より早い 15:10 で、15:12 に取った時点で締め切られている
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): "15:10", (24, 2): "15:45"})
    recorder.run(parse_schedule(PROGRAM, "20261229"))
    assert recorder.fetched == [(24, 1, "15:12"), (24, 2, "15:40")]
    assert [n[1:3] for n in recorder.notified] == [(24, 2)]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_通知が失敗してもそのレースは記録済みで後続レースを続け_理由を1行で出力する(tmp_path, capsys):
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): "15:17", (24, 2): "15:45"})

    def failing_on_odds(day, venue, no, odds, scheduled_deadline, page_deadline):
        raise OSError("接続\nできません")

    recorder.run(parse_schedule(PROGRAM, "20261229"), on_odds=failing_on_odds)
    assert recorder.fetched == [(24, 1, "15:12"), (24, 2, "15:40")]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}
    assert capsys.readouterr().out.splitlines() == [
        "recorded 20261229 v24 1R -5m",
        "notify error 20261229 v24 1R -5m: OSError: 接続 できません",
        "recorded 20261229 v24 2R -5m",
        "notify error 20261229 v24 2R -5m: OSError: 接続 できません",
    ]


def test_通知したレースは_保存から戻るまでに時刻が進んでも記録済みになる(tmp_path):
    # 1R はページの締切が 15:19（5分前は 15:14）。15:12:00 に保存した行は「2分以上早い」のちょうど境目
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): "15:19", (24, 2): "15:45"})

    def slow_fetch(day, venue, no, out_dir, scheduled_deadline=None):
        row = recorder.fetch(day, venue, no, out_dir, scheduled_deadline)
        recorder.sleep(1)  # 行を保存してから戻るまでに1秒進む
        return row

    run_schedule(
        parse_schedule(PROGRAM, "20261229"),
        out_dir=tmp_path,
        now=recorder.now,
        sleep=recorder.sleep,
        fetch=slow_fetch,
        on_odds=recorder.on_odds,
    )
    # 再起動後は保存した行の時刻で判断するので、通知したのに記録済みでないレースがあると、取り直してもう一度通知してしまう
    assert sorted(n[1:3] for n in recorder.notified) == [(24, 1), (24, 2)]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_evが読むのは通知の対象になった行だけ(tmp_path):
    # 2場1R は 10:25 に取れて通知される。24場1R はページの締切 16:28 が番組表より遅く、15:12 の行は早すぎ、取り直しは失敗する。
    # 24場2R はページの締切 15:39 を過ぎた 15:40 に取れる
    recorder = Recorder(tmp_path, at(10, 20), {(2, 1): "10:30", (24, 1): "16:28", (24, 2): "15:39"})

    def fetch(day, venue, no, out_dir, scheduled_deadline=None):
        try:
            return recorder.fetch(day, venue, no, out_dir, scheduled_deadline)
        finally:
            if (venue, no) == (24, 1):
                recorder.page_deadlines[(24, 1)] = OSError("timed out")

    run_schedule(
        parse_schedule(PROGRAM, "20261229"),
        out_dir=tmp_path,
        now=recorder.now,
        sleep=recorder.sleep,
        fetch=fetch,
        on_odds=recorder.on_odds,
    )
    assert recorder.fetched == [(2, 1, "10:25"), (24, 1, "15:12"), (24, 2, "15:40"), (24, 1, "16:23")]
    assert [(row["venue"], row["no"]) for row in recorder.rows()] == [(2, 1), (24, 1), (24, 2)]
    assert [n[1:3] for n in recorder.notified] == [(2, 1)]
    assert set(load_odds(tmp_path)) == {("261229", 2, 1)}


def test_発売前でオッズを読めなかったレースもページの締切が遅ければその前に取り直す(tmp_path):
    not_on_sale = ValueError("oddstf のオッズ件数が足りません: 0")
    not_on_sale.page_deadline = "16:28"
    recorder = Recorder(tmp_path, at(15, 10), {(24, 1): not_on_sale, (24, 2): "15:45"})

    def open_sale(seconds):
        recorder.sleep(seconds)
        if recorder.clock >= at(16, 0):
            recorder.page_deadlines[(24, 1)] = "16:28"

    run_schedule(
        parse_schedule(PROGRAM, "20261229"),
        out_dir=tmp_path,
        lead_minutes=5,
        now=recorder.now,
        sleep=open_sale,
        fetch=recorder.fetch,
        on_odds=recorder.on_odds,
    )
    assert recorder.fetched == [(24, 1, "15:12"), (24, 2, "15:40"), (24, 1, "16:23")]
    assert [n[1:3] for n in recorder.notified] == [(24, 2), (24, 1)]
    assert recorded_keys(tmp_path, "20261229") == {(24, 1), (24, 2)}


def test_ページの締切の5分後以降に取れた行だけを確定とする():
    def row(captured, page_deadline="15:17"):
        return {"day": "20261229", "captured_at": f"2026-12-29T{captured}+09:00", "page_deadline": page_deadline}

    assert is_final(row("15:22:00"))
    assert not is_final(row("15:21:59"))
    assert not is_final(row("15:10:00"))
    assert not is_final(row("15:22:00", page_deadline=None))


FINAL_RACES = [
    ScheduledRace("20261229", 24, no, datetime(2026, 12, 29, 10, minute, tzinfo=JST))
    for no, minute in ((1, 0), (2, 30))
]


def run_final_with(recorder):
    run_final(FINAL_RACES, out_dir=recorder.out_dir, now=recorder.now, sleep=recorder.sleep, fetch=recorder.fetch)


def test_確定オッズは締切の5分後に1回ずつ取る(tmp_path, capsys):
    recorder = Recorder(tmp_path, at(9, 0), {(24, 1): "10:00", (24, 2): "10:30"})
    run_final_with(recorder)
    assert recorder.fetched == [(24, 1, "10:05"), (24, 2, "10:35")]
    assert capsys.readouterr().out.splitlines() == [
        "final recorded 20261229 v24 1R",
        "final recorded 20261229 v24 2R",
    ]


def test_確定の行があるレースは取らず_早すぎる行しかないレースは取る(tmp_path):
    for no, captured in ((1, "10:05"), (2, "10:20")):
        page_deadline = "10:00" if no == 1 else "10:30"
        save_snapshot(
            tmp_path,
            "20261229",
            24,
            no,
            {"単勝": {"1": 1.5}},
            captured_at=f"2026-12-29T{captured}:00+09:00",
            page_deadline=page_deadline,
        )
    with (tmp_path / "20261229.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"venue": 24, broken\n')
    recorder = Recorder(tmp_path, at(11, 0), {(24, 2): "10:30"})
    run_final_with(recorder)
    assert recorder.fetched == [(24, 2, "11:00")]


def test_ページの締切が番組表より遅いレースは_ページの締切の5分後に取り直す(tmp_path, capsys):
    recorder = Recorder(tmp_path, at(9, 0), {(24, 1): "10:40", (24, 2): "10:30"})
    run_final_with(recorder)
    assert recorder.fetched == [(24, 1, "10:05"), (24, 2, "10:35"), (24, 1, "10:45")]
    assert [is_final(row) for row in recorder.rows()] == [False, True, True]
    assert capsys.readouterr().out.splitlines()[0] == "final too early 20261229 v24 1R: page deadline 10:40"


def test_確定オッズの取得に失敗しても後続レースは取る(tmp_path, capsys):
    recorder = Recorder(tmp_path, at(9, 0), {(24, 1): ValueError("オッズ欄がありません"), (24, 2): "10:30"})
    run_final_with(recorder)
    assert recorder.fetched == [(24, 1, "10:05"), (24, 2, "10:35")]
    assert capsys.readouterr().out.splitlines() == [
        "final error 20261229 v24 1R: オッズ欄がありません",
        "final recorded 20261229 v24 2R",
    ]


def test_確定の行は締切前の行を読む処理に混ざらない(tmp_path):
    save_snapshot(tmp_path, "20261230", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-30T15:12:00+09:00")
    before = load_odds(tmp_path), recorded_keys(tmp_path, "20261230")
    for no in (1, 2):
        save_snapshot(
            tmp_path / "final",
            "20261230",
            24,
            no,
            {"単勝": {"1": 9.9}},
            captured_at="2026-12-30T15:12:00+09:00",
        )
    assert (load_odds(tmp_path), recorded_keys(tmp_path, "20261230")) == before
