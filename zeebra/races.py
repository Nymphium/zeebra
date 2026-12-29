"""BOATRACE公式が配布する番組表(B)と競走成績(K)を読み、レースごとにまとめる。"""

import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path

CLASSES = {"B2": 0, "B1": 1, "A2": 2, "A1": 3}
RATE = r"\s*(\d+\.\d\d)"
PCT = r"(?:100\.00|\s+\d{1,2}\.\d\d)"
RACER = re.compile(
    rf"([1-6]) \d{{4}}.*?(\d{{2}})\D{{2}}\d{{2}}(A1|A2|B1|B2){RATE * 4}\s*\d{{1,3}}({PCT})\s*\d{{1,3}}({PCT})(?: (.{{0,12}}))?"
)
RACE_HEAD = re.compile(r"\s+(\d{1,2})R\s.*H\d+m.*風\s+\S*\s+(\d+)m\s+波\s+(\d+)cm")
FINISH = re.compile(r"\s+(\S{1,2})\s+([1-6]) \d{4} .*?\d+\s+\d+\s+(?:(\d\.\d\d)|K)\s")
KIND = re.compile(r"\s+(単勝|複勝|2連単|2連複|拡連複|3連単|3連複)\s")


@dataclass(frozen=True)
class Race:
    day: str
    venue: int
    no: int
    racers: tuple  # 艇番順の (級別, 全国勝率, 全国2率, 当地勝率, 当地2率, モーター2率, ボート2率)
    exhibition: tuple  # 艇番順の展示タイム。欠場は None
    wind: int
    wave: int
    order: tuple  # 3着までの艇番
    void: frozenset  # フライング・出遅れ・欠場で返還になる艇番
    payouts: dict  # 券種 → {当たりの組: 100円あたりの払戻金}
    ages: tuple = ()  # 艇番順の年齢
    series: tuple = ()  # 艇番順の今節成績の平均着順。未出走は None


def _lines(text):
    return unicodedata.normalize("NFKC", text).splitlines()


def _series_avg(text):
    places = [int(c) for c in (text or "") if c in "123456"]
    return sum(places) / len(places) if places else None


def _program(text):
    races, venue, no = {}, None, None
    for line in _lines(text):
        if m := re.match(r"(\d\d)BBGN", line):
            venue = int(m[1])
        elif m := re.match(r"\s*(\d{1,2})R\s.*締切予定", line):
            no = int(m[1])
        elif m := RACER.match(line):
            groups = m.groups()
            races.setdefault((venue, no), {})[int(groups[0])] = (
                (CLASSES[groups[2]], *map(float, groups[3:9])),
                int(groups[1]),
                _series_avg(groups[9]),
            )
    return races


def _results(text):
    races, venue, race, kind = {}, None, None, None
    for line in _lines(text):
        if m := re.match(r"(\d\d)KBGN", line):
            venue, race = int(m[1]), None
        elif m := RACE_HEAD.match(line):
            race = {"wind": int(m[2]), "wave": int(m[3]), "place": {}, "exhibition": {}, "payouts": {}}
            races[venue, int(m[1])], kind = race, None
        elif re.match(r"\s+\d{1,2}R\s", line):
            race = None  # 中止など、成績のないレース
        elif race is None:
            continue
        elif m := FINISH.match(line):
            race["place"][int(m[2])] = m[1]
            race["exhibition"][int(m[2])] = float(m[3]) or None if m[3] else None
        else:
            if m := KIND.match(line):
                kind, line = m[1], line[m.end() :]
            if kind:
                combo = r"([1-6])" if kind in ("単勝", "複勝") else r"([1-6](?:-[1-6])+)"
                for ticket, yen in re.findall(rf"(?<!\S){combo}\s+(\d{{2,}})(?!\S)", line):
                    race["payouts"].setdefault(kind, {})[tuple(map(int, ticket.split("-")))] = int(yen)
    return races


def parse(day, program, results):
    """1日分を読む。6艇立てで、3着までが同着なしに決まったレースだけを返す。"""
    entries, races = _program(program), []
    for (venue, no), r in _results(results).items():
        racers = entries.get((venue, no), {})
        order = tuple(b for p in ("01", "02", "03") for b, place in r["place"].items() if place == p)
        single = all(len(r["payouts"].get(kind, {})) == 1 for kind in ("単勝", "2連単", "2連複", "3連単", "3連複"))
        if len(racers) == len(r["place"]) == 6 and len(order) == 3 and single:
            races.append(
                Race(
                    day,
                    venue,
                    no,
                    tuple(racers[b][0] for b in range(1, 7)),
                    tuple(r["exhibition"][b] for b in range(1, 7)),
                    r["wind"],
                    r["wave"],
                    order,
                    frozenset(b for b, place in r["place"].items() if place[0] in "FLK"),
                    r["payouts"],
                    tuple(racers[b][1] for b in range(1, 7)),
                    tuple(racers[b][2] for b in range(1, 7)),
                )
            )
    return races


def _extract(path):
    return subprocess.run(["7z", "e", "-so", path], check=True, capture_output=True).stdout.decode("cp932", "replace")


def load(directory):
    """番組表と成績が両方ある日を、古い順にすべて読む。"""
    races = []
    for k in sorted(Path(directory).glob("k*.lzh")):
        b = k.with_name("b" + k.name[1:])
        if b.exists() and b.stat().st_size and k.stat().st_size:
            races += parse(k.stem[1:], _extract(b), _extract(k))
    return races
