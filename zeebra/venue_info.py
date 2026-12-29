"""場マスタ、番組表の開催・レース詳細パーサ、および Open-Meteo 天気取得。"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime

from zeebra.races import _lines
from zeebra.schedule import JST

VENUE_INFO: dict[int, tuple[str, str, float, float]] = {
    1: ("桐生", "群馬県", 36.3917, 139.2981),
    2: ("戸田", "埼玉県", 35.8039, 139.6714),
    3: ("江戸川", "東京都", 35.6897, 139.8556),
    4: ("平和島", "東京都", 35.5889, 139.7417),
    5: ("多摩川", "東京都", 35.6611, 139.5036),
    6: ("浜名湖", "静岡県", 34.7003, 137.5903),
    7: ("蒲郡", "愛知県", 34.8197, 137.2131),
    8: ("常滑", "愛知県", 34.8964, 136.8325),
    9: ("津", "三重県", 34.6772, 136.5064),
    10: ("三国", "福井県", 36.2242, 136.1706),
    11: ("びわこ", "滋賀県", 35.0258, 135.8628),
    12: ("住之江", "大阪府", 34.6064, 135.4744),
    13: ("尼崎", "兵庫県", 34.7219, 135.4369),
    14: ("鳴門", "徳島県", 34.1972, 134.6228),
    15: ("丸亀", "香川県", 34.3008, 133.7972),
    16: ("児島", "岡山県", 34.4608, 133.8161),
    17: ("宮島", "広島県", 34.3161, 132.3097),
    18: ("徳山", "山口県", 34.0319, 131.8383),
    19: ("下関", "山口県", 34.0006, 130.9906),
    20: ("若松", "福岡県", 33.9022, 130.7850),
    21: ("芦屋", "福岡県", 33.8906, 130.6778),
    22: ("福岡", "福岡県", 33.5975, 130.3914),
    23: ("唐津", "佐賀県", 33.4281, 129.9975),
    24: ("大村", "長崎県", 32.9056, 129.9514),
}

_BBGN = re.compile(r"(\d\d)BBGN")
_BEND = re.compile(r"(\d\d)BEND")
_DAY_LABEL = re.compile(r"(?:第\s*\d+\s*日|初\s*日|最\s*終\s*日)")
_HEADER_DATE_TITLE = re.compile(r"\d{1,2}月\s*\d{1,2}日\s+(.+?)(?:\s+(?:第\s*\d+\s*日|初\s*日|最\s*終\s*日))?\s*$")
_RACE_LINE = re.compile(r"\s*(\d{1,2})R\s+(.*?)\s+H\d+m.*締切予定\s*(\d{1,2}):(\d{2})")
_RACE_LINE_FALLBACK = re.compile(r"\s*(\d{1,2})R\s+(.*?)\s*(?:電話投票)?締切予定\s*(\d{1,2}):(\d{2})")
_COMPASS_8 = ("北", "北東", "東", "南東", "南", "南西", "西", "北西")


@dataclass(frozen=True)
class MeetingInfo:
    venue: int
    title: str
    day_label: str


@dataclass(frozen=True)
class RaceDetail:
    day: str
    venue: int
    no: int
    title: str
    deadline: datetime


def _extract_fallback_title(line: str) -> str:
    if match := _HEADER_DATE_TITLE.search(line):
        return match[1].strip()
    stripped = _DAY_LABEL.sub("", line).strip()
    return stripped


def parse_meetings(program_text: str, day: str) -> tuple[dict[int, MeetingInfo], list[RaceDetail]]:
    """番組表テキストから場ごとの開催情報と、締切時刻順のレース詳細を抽出する。"""
    y, m, d = int(day[:4]), int(day[4:6]), int(day[6:8])
    meetings: dict[int, MeetingInfo] = {}
    races: list[RaceDetail] = []

    venue: int | None = None
    title = ""
    day_label = ""
    after_bbgn = False
    after_banner = False
    in_races = False

    def flush() -> None:
        if venue is not None:
            meetings[venue] = MeetingInfo(venue=venue, title=title, day_label=day_label)

    for line in _lines(program_text):
        if match := _BBGN.match(line):
            flush()
            venue = int(match[1])
            title = ""
            day_label = ""
            after_bbgn = True
            after_banner = False
            in_races = False
            continue
        if venue is None:
            continue
        if _BEND.match(line):
            flush()
            venue = None
            continue
        if rm := _RACE_LINE.match(line) or _RACE_LINE_FALLBACK.match(line):
            in_races = True
            after_bbgn = False
            after_banner = False
            deadline = datetime(y, m, d, int(rm[3]), int(rm[4]), tzinfo=JST)
            races.append(RaceDetail(day=day, venue=venue, no=int(rm[1]), title=rm[2].strip(), deadline=deadline))
            continue
        if in_races:
            continue
        if after_banner:
            stripped = line.strip()
            if stripped:
                title = stripped
                after_banner = False
            continue
        if "*** 番組表 ***" in line:
            after_banner = True
            after_bbgn = False
            continue
        if not day_label and (dm := _DAY_LABEL.search(line)):
            day_label = re.sub(r"\s+", "", dm[0])
        if after_bbgn:
            stripped = line.strip()
            if stripped:
                after_bbgn = False
                if not title:
                    title = _extract_fallback_title(stripped)

    flush()
    races.sort(key=lambda r: (r.deadline, r.venue, r.no))
    return meetings, races


def wind_direction_jp(deg: float | None) -> str:
    """風向角度 (0-360) を8方位の日本語表記に変換する。None は空文字。"""
    if deg is None:
        return ""
    idx = int(((deg % 360) + 22.5) // 45) % 8
    return _COMPASS_8[idx]


def weather_label(code: int | None) -> tuple[str, str]:
    """WMO 天気コードを (絵文字, 日本語ラベル) に変換する。"""
    if code is None:
        return ("🌡️", "不明")
    if code == 0:
        return ("☀️", "快晴")
    if code == 1:
        return ("🌤️", "晴れ")
    if code == 2:
        return ("⛅", "一部曇り")
    if code == 3:
        return ("☁️", "曇り")
    if code in (45, 48):
        return ("🌫️", "霧")
    if 51 <= code <= 57:
        return ("🌦️", "霧雨")
    if 61 <= code <= 67:
        return ("🌧️", "雨")
    if 71 <= code <= 77:
        return ("❄️", "雪")
    if 80 <= code <= 82:
        return ("🌧️", "にわか雨")
    if 85 <= code <= 86:
        return ("🌨️", "にわか雪")
    if 95 <= code <= 99:
        return ("⛈️", "雷雨")
    return ("🌡️", "不明")


def fetch_weather(
    venues: list[int] | tuple[int, ...] | set[int],
    opener=urllib.request.urlopen,
    timeout: float = 5.0,
) -> dict[int, dict]:
    """指定された場の現在天気を Open-Meteo から1回のバッチ GET で取得する。"""
    codes = sorted({int(v) for v in venues if int(v) in VENUE_INFO})
    if not codes:
        return {}

    lats = ",".join(str(VENUE_INFO[c][2]) for c in codes)
    lons = ",".join(str(VENUE_INFO[c][3]) for c in codes)
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lats}&longitude={lons}"
        "&current=temperature_2m,weather_code,wind_speed_10m,wind_direction_10m"
        "&wind_speed_unit=ms&timezone=Asia%2FTokyo"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    try:
        with opener(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if len(codes) == 1 and isinstance(payload, dict):
            items = [payload]
        elif isinstance(payload, list) and len(payload) == len(codes):
            items = payload
        else:
            return {}

        result: dict[int, dict] = {}
        for code, item in zip(codes, items):
            current = item["current"]
            temp_raw = current.get("temperature_2m")
            wcode_raw = current.get("weather_code")
            wind_raw = current.get("wind_speed_10m")
            dir_raw = current.get("wind_direction_10m")

            temp_c = float(temp_raw) if temp_raw is not None else None
            wcode = int(wcode_raw) if wcode_raw is not None else None
            wind_ms = float(wind_raw) if wind_raw is not None else None
            wind_dir = wind_direction_jp(float(dir_raw) if dir_raw is not None else None)
            icon, label = weather_label(wcode)
            result[code] = {
                "temp_c": temp_c,
                "weather_code": wcode,
                "icon": icon,
                "label": label,
                "wind_ms": wind_ms,
                "wind_dir": wind_dir,
            }
        return result
    except (OSError, urllib.error.URLError, ValueError, KeyError, TypeError):
        return {}
