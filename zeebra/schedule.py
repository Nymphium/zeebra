"""番組表(B)の締切予定時刻をもとに、締切前オッズを低頻度で自動記録する。"""

import heapq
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


def _page_time(day, page_deadline):
    """ページの締切予定 (HH:MM) を開催日の時刻にする。読めていなければ None。"""
    try:
        return datetime.strptime(day + page_deadline, "%Y%m%d%H:%M").replace(tzinfo=JST)
    except (TypeError, ValueError):
        return None


def _retake_at(day, page_deadline, scheduled_deadline, captured_at, lead_minutes):
    """早すぎる取得なら、取り直す時刻（ページの締切の lead_minutes 分前）を返す。早すぎなければ None。

    早すぎるとは、ページの締切予定が番組表より遅く、取得がその lead_minutes 分前より2分以上早いこと。
    """
    deadline = _page_time(day, page_deadline)
    if deadline is None or scheduled_deadline is None:
        return None
    target = deadline - timedelta(minutes=lead_minutes)
    early = deadline > scheduled_deadline and captured_at <= target - timedelta(minutes=2)
    return target if early else None


def _recorded(out_dir, day, lead_minutes):
    """その日の JSONL から (取り直しの要らない (場, レース) の集合, 早すぎる行しかないレース → 取り直す時刻) を返す。"""
    path = Path(out_dir) / f"{day}.jsonl"
    done, retakes = set(), {}
    if not path.exists():
        return done, retakes
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (int(row["venue"]), int(row["no"]))
                scheduled = row.get("scheduled_deadline")
                retake = _retake_at(
                    day,
                    row.get("page_deadline"),
                    datetime.fromisoformat(scheduled) if scheduled else None,
                    datetime.fromisoformat(row["captured_at"]),
                    lead_minutes,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            if retake is None:
                done.add(key)
            else:
                retakes[key] = retake
    return done, {key: retake for key, retake in retakes.items() if key not in done}


def recorded_keys(out_dir, day, lead_minutes=5):
    """その日の JSONL に記録済みの (場, レース) 集合を返す。早すぎる行しかないレースは含めない。"""
    return _recorded(out_dir, day, lead_minutes)[0]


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
    on_odds=None,
):
    """締切 lead_minutes 分前に各レースのオッズを記録する。既記録・締切済みはスキップする。

    ページの締切予定が番組表より遅くて早すぎた記録は、ページの締切の lead_minutes 分前に取り直す。
    on_odds(day, venue, no, odds, scheduled_deadline, page_deadline) は、
    早すぎず、ページの締切も過ぎていない記録を保存できたときにだけ呼ぶ。
    """
    lead = timedelta(minutes=lead_minutes)
    recorded = {day: _recorded(out_dir, day, lead_minutes) for day in {race.day for race in races}}
    queue = []  # (取得する時刻, 並び順, レース, その取得が間に合う締切)
    for order, race in enumerate(races):
        done, retakes = recorded[race.day]
        key = (race.venue, race.no)
        if key not in done:
            target = retakes.get(key, race.deadline - lead)
            heapq.heappush(queue, (target, order, race, target + lead))
    last_fetch = None
    while queue:
        target, order, race, deadline = heapq.heappop(queue)
        if now() >= deadline:
            continue
        wait = (target - now()).total_seconds()
        if last_fetch is not None:
            wait = max(wait, gap_seconds - (now() - last_fetch).total_seconds())
        if wait > 0:
            sleep(wait)
        if now() >= deadline:
            continue
        label = f"{race.day} v{race.venue:02d} {race.no}R"
        try:
            row = fetch(race.day, race.venue, race.no, out_dir=out_dir, scheduled_deadline=race.deadline.isoformat())
            page_deadline = row.get("page_deadline")
        except Exception as err:  # noqa: BLE001 - IncompleteRead や BadStatusLine でも後続レースを止めない
            print(f"error {label}: {err}", flush=True)
            # 発売前でオッズを読めなかったときも、ページの締切予定が分かれば取り直せる
            row, page_deadline = None, getattr(err, "page_deadline", None)
        last_fetch = now()
        retake = _retake_at(race.day, page_deadline, race.deadline, last_fetch, lead_minutes)
        if retake is not None:
            heapq.heappush(queue, (retake, order, race, retake + lead))
            print(f"too early {label}: page deadline {page_deadline}, retake at {retake:%H:%M}", flush=True)
        elif row is not None:
            print(f"recorded {label}", flush=True)
            closes = _page_time(race.day, page_deadline)
            # ページの締切予定を読めなかった記録は、番組表の締切前に取れているので締切前として扱う
            if on_odds is not None and (closes is None or last_fetch < closes):
                try:
                    on_odds(race.day, race.venue, race.no, row["odds"], row.get("scheduled_deadline"), page_deadline)
                except Exception as err:  # noqa: BLE001 - 通知の失敗で記録を止めない
                    print(f"notify error {label}: {err}", flush=True)
