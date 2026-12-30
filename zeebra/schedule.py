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


def _row_retake_at(row, lead_minutes):
    """保存した行が早すぎるなら取り直す時刻、早すぎなければ None。"""
    scheduled = row.get("scheduled_deadline")
    return _retake_at(
        row["day"],
        row.get("page_deadline"),
        datetime.fromisoformat(scheduled) if scheduled else None,
        datetime.fromisoformat(row["captured_at"]),
        lead_minutes,
    )


def notifiable(row, lead_minutes=5):
    """保存した行が通知の対象かどうか。早すぎて取り直す行と、ページの締切を過ぎてから取れた行は対象にしない。

    record が通知する行と ev が集計する行が食い違わないよう、どちらもこの関数で決める。
    """
    closes = _page_time(row["day"], row.get("page_deadline"))
    # ページの締切予定を読めなかった行は、番組表の締切前に取れているので締切前として扱う
    before_close = closes is None or datetime.fromisoformat(row["captured_at"]) < closes
    return before_close and _row_retake_at(row, lead_minutes) is None


def is_final(row, settle_minutes=5):
    """保存した行が確定オッズかどうか。ページの締切予定から settle_minutes 分以上たって取れた行だけを確定とする。"""
    # 番組表より実際の締切が遅い日は、番組表の時刻だけで判断すると発売中のオッズを確定にしてしまう
    closes = _page_time(row["day"], row.get("page_deadline"))
    return closes is not None and datetime.fromisoformat(row["captured_at"]) >= closes + timedelta(
        minutes=settle_minutes
    )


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
                retake = _row_retake_at(row, lead_minutes)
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
    on_odds(day, venue, no, odds, scheduled_deadline, page_deadline) は、通知の対象になる行（notifiable）を保存できたときにだけ呼ぶ。
    on_odds が例外を出しても、理由を1行出力して記録を続ける。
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
        label = f"{race.day} v{race.venue:02d} {race.no}R -{lead_minutes}m"
        try:
            row = fetch(race.day, race.venue, race.no, out_dir=out_dir, scheduled_deadline=race.deadline.isoformat())
            # 再起動後の判断と食い違わないよう、取り直しも通知も保存した行の時刻で決める
            page_deadline, retake = row.get("page_deadline"), _row_retake_at(row, lead_minutes)
        except Exception as err:  # noqa: BLE001 - IncompleteRead や BadStatusLine でも後続レースを止めない
            print(f"error {label}: {err}", flush=True)
            # 発売前でオッズを読めなかったときも、ページの締切予定が分かれば取り直せる
            row, page_deadline = None, getattr(err, "page_deadline", None)
            retake = _retake_at(race.day, page_deadline, race.deadline, now(), lead_minutes)
        last_fetch = now()
        if retake is not None:
            heapq.heappush(queue, (retake, order, race, retake + lead))
            print(f"too early {label}: page deadline {page_deadline}, retake at {retake:%H:%M}", flush=True)
        elif row is not None:
            print(f"recorded {label}", flush=True)
            if on_odds is not None and notifiable(row, lead_minutes):
                try:
                    on_odds(race.day, race.venue, race.no, row["odds"], row.get("scheduled_deadline"), page_deadline)
                except Exception as err:  # noqa: BLE001 - 通知の失敗で記録を止めない
                    print(f"notify error {label}: {type(err).__name__}: {' '.join(str(err).split())}", flush=True)


def run_final(
    races,
    out_dir=Path("data/odds/final"),
    settle_minutes=5,
    gap_seconds=1.0,
    now=lambda: datetime.now(JST),
    sleep=time.sleep,
    fetch=fetch_odds,
):
    """各レースの確定オッズを、締切の settle_minutes 分後以降に1回ずつ記録する。確定の行があるレースは飛ばす。

    ページの締切予定が番組表より遅くて早すぎた行は残し、ページの締切の settle_minutes 分後に取り直す。
    """
    settle = timedelta(minutes=settle_minutes)
    done = set()  # (開催日, 場, レース)
    for day in {race.day for race in races}:
        path = Path(out_dir) / f"{day}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if is_final(row, settle_minutes):
                        done.add((day, int(row["venue"]), int(row["no"])))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    queue = [  # (取得する時刻, 並び順, レース)
        (race.deadline + settle, order, race)
        for order, race in enumerate(races)
        if (race.day, race.venue, race.no) not in done
    ]
    heapq.heapify(queue)
    last_fetch = None
    while queue:
        target, order, race = heapq.heappop(queue)
        wait = (target - now()).total_seconds()
        if last_fetch is not None:
            wait = max(wait, gap_seconds - (now() - last_fetch).total_seconds())
        if wait > 0:
            sleep(wait)
        label = f"{race.day} v{race.venue:02d} {race.no}R"
        started = now()
        try:
            row = fetch(race.day, race.venue, race.no, out_dir=out_dir, scheduled_deadline=race.deadline.isoformat())
            final = is_final(row, settle_minutes)
            page_deadline = row.get("page_deadline")
            closes = _page_time(race.day, page_deadline)
        except Exception as err:  # noqa: BLE001 - 1レースの失敗で後続レースを止めない
            print(f"final error {label}: {err}", flush=True)
        else:
            if final:
                print(f"final recorded {label}", flush=True)
            # 取得した時刻より後にだけ入れ直し、同じレースを取り続けないようにする
            elif closes is not None and closes + settle > started:
                heapq.heappush(queue, (closes + settle, order, race))
                print(f"final too early {label}: page deadline {page_deadline}", flush=True)
        last_fetch = now()
