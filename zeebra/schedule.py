"""番組表(B)の締切予定時刻をもとに、締切前オッズを低頻度で自動記録する。"""

import json
import re
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from zeebra.odds import fetch_odds
from zeebra.races import _extract, _lines

JST = timezone(timedelta(hours=9))
_DEADLINE = re.compile(r"\s*(\d{1,2})R\s.*締切予定\s*(\d{1,2}):(\d{2})")


@dataclass(frozen=True)
class ScheduledRace:
    day: str  # YYYYMMDD
    venue: int
    no: int
    deadline: datetime  # JST


def parse_schedule(program_text, day):
    """番組表テキストから (開催日, 場, レース, 締切時刻) を時刻順に返す。"""
    y, m, d = int(day[:4]), int(day[4:6]), int(day[6:8])
    races, venue = [], None
    for line in _lines(program_text):
        if match := re.match(r"(\d\d)BBGN", line):
            venue = int(match[1])
        elif venue is not None and (match := _DEADLINE.match(line)):
            deadline = datetime(y, m, d, int(match[2]), int(match[3]), tzinfo=JST)
            races.append(ScheduledRace(day, venue, int(match[1]), deadline))
    return sorted(races, key=lambda r: (r.deadline, r.venue, r.no))


def recorded_keys(out_dir, day):
    """その日の JSONL にすでに記録済みの (場, レース) 集合を返す。"""
    path = Path(out_dir) / f"{day}.jsonl"
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                keys.add((int(row["venue"]), int(row["no"])))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return keys


def load_program(day, data_dir=Path("data")):
    """番組表ファイル(bYYMMDD.lzh)を読む。手元になければ公式配布元から1件取得する。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"b{day[2:]}.lzh"
    if not path.exists():
        url = f"https://www1.mbrace.or.jp/od2/B/{day[:6]}/{path.name}"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    return _extract(path)


def run_schedule(
    races,
    out_dir=Path("data/odds"),
    lead_minutes=5,
    gap_seconds=1.0,
    now=lambda: datetime.now(JST),
    sleep=time.sleep,
    fetch=fetch_odds,
):
    """締切 lead_minutes 分前に各レースのオッズを記録する。既記録・締切済みはスキップする。"""
    done = set()
    last_day = None
    last_fetch = None
    for race in races:
        if race.day != last_day:
            done = recorded_keys(out_dir, race.day)
            last_day = race.day
        if (race.venue, race.no) in done or now() >= race.deadline:
            continue
        target = race.deadline - timedelta(minutes=lead_minutes)
        wait = (target - now()).total_seconds()
        if last_fetch is not None:
            wait = max(wait, gap_seconds - (now() - last_fetch).total_seconds())
        if wait > 0:
            sleep(wait)
        if now() >= race.deadline:
            continue
        try:
            fetch(race.day, race.venue, race.no, out_dir=out_dir, scheduled_deadline=race.deadline.isoformat())
            done.add((race.venue, race.no))
            print(f"recorded {race.day} v{race.venue:02d} {race.no}R", flush=True)
        except Exception as err:  # noqa: BLE001 - IncompleteRead や BadStatusLine でも後続レースを止めない
            print(f"error {race.day} v{race.venue:02d} {race.no}R: {err}", flush=True)
        last_fetch = now()
