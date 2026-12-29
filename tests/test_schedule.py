"""番組表の締切予定から、締切前のオッズ取得スケジュールを検証する。"""

from datetime import datetime, timedelta, timezone

from zeebra.odds import save_snapshot
from zeebra.schedule import ScheduledRace, parse_schedule, recorded_keys, run_schedule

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
        save_snapshot(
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


def test_記録済みレースをスキップして再開できる(tmp_path):
    races = parse_schedule(PROGRAM, "20261229")
    save_snapshot(tmp_path, "20261229", 24, 1, {"単勝": {"1": 1.5}}, captured_at="2026-12-29T15:12:00+09:00")
    clock = [datetime(2026, 12, 29, 15, 10, tzinfo=JST)]
    fetched = []

    def fake_sleep(seconds):
        clock[0] += timedelta(seconds=seconds)

    def fake_fetch(day, venue, no, out_dir, scheduled_deadline=None):
        fetched.append((day, venue, no))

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

    run_schedule(races, out_dir=tmp_path, lead_minutes=5, now=lambda: clock[0], sleep=fake_sleep, fetch=fake_fetch)
    assert fetched == [("20261229", 24, 2)]
