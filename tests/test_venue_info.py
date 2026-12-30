"""場マスタ、番組表の開催・レース詳細パーサ、天気取得のテスト。"""

import json
import urllib.error
from datetime import datetime
from urllib.parse import parse_qs, urlparse

from tests.test_races import PROGRAM as MINIMAL_PROGRAM
from zeebra.schedule import JST
from zeebra.venue_info import (
    VENUE_INFO,
    MeetingInfo,
    RaceDetail,
    fetch_weather,
    parse_meetings,
    weather_label,
    wind_direction_jp,
)

MULTI_VENUE_PROGRAM = """STARTB
23BBGN
ボートレース唐 津   12月30日  第67回佐賀県選手権  第 2日

                            *** 番組表 ***

          第67回佐賀県選手権 唐津ぴ~ぷる杯       

   第 2日          2026年12月30日                  ボートレース唐 津

               -内容については主催者発行のものと照合して下さい-


 1R  朝1戦             H1800m  電話投票締切予定08:43 
-------------------------------------------------------------------------------
 2R  モー2ング戦          H1800m  電話投票締切予定09:09 
23BEND
22BBGN
ボートレース福 岡   12月30日  歳末特選・福岡ソフト  最終日

                            *** 番組表 ***

          歳末特選・福岡ソフトバンクホークス杯       

   最終日          2026年12月30日                  ボートレース福 岡

 1R  カタメン1一          H1800m  電話投票締切予定10:48 
12R  優勝戦             H1800m  電話投票締切予定16:30 
22BEND
02BBGN
ボートレース戸 田   12月30日  戸田ウィンターカップ  初 日
 1R  一般戦  電話投票締切予定08:40
02BEND
"""


class _DummyResponse:
    def __init__(self, payload: object):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_24場すべてのマスタが定義されている():
    assert set(VENUE_INFO.keys()) == set(range(1, 25))
    assert VENUE_INFO[1] == ("桐生", "群馬県", 36.3917, 139.2981)
    assert VENUE_INFO[23] == ("唐津", "佐賀県", 33.4281, 129.9975)
    assert VENUE_INFO[24] == ("大村", "長崎県", 32.9056, 129.9514)


def test_複数場の番組表から開催タイトルと日次とレース詳細を時刻順に読む():
    meetings, races = parse_meetings(MULTI_VENUE_PROGRAM, "20261230")

    assert meetings == {
        23: MeetingInfo(venue=23, title="第67回佐賀県選手権 唐津ぴ~ぷる杯", day_label="第2日"),
        22: MeetingInfo(venue=22, title="歳末特選・福岡ソフトバンクホークス杯", day_label="最終日"),
        2: MeetingInfo(venue=2, title="戸田ウィンターカップ", day_label="初日"),
    }
    assert races == [
        RaceDetail("20261230", 2, 1, "一般戦", datetime(2026, 12, 30, 8, 40, tzinfo=JST)),
        RaceDetail("20261230", 23, 1, "朝1戦", datetime(2026, 12, 30, 8, 43, tzinfo=JST)),
        RaceDetail("20261230", 23, 2, "モー2ング戦", datetime(2026, 12, 30, 9, 9, tzinfo=JST)),
        RaceDetail("20261230", 22, 1, "カタメン1一", datetime(2026, 12, 30, 10, 48, tzinfo=JST)),
        RaceDetail("20261230", 22, 12, "優勝戦", datetime(2026, 12, 30, 16, 30, tzinfo=JST)),
    ]


def test_最小限の番組表フィクスチャも読める():
    meetings, races = parse_meetings(MINIMAL_PROGRAM, "20261226")

    assert meetings == {24: MeetingInfo(venue=24, title="", day_label="")}
    assert races == [
        RaceDetail("20261226", 24, 1, "予選", datetime(2026, 12, 26, 15, 17, tzinfo=JST)),
    ]


def test_風向角度を8方位の日本語に変換する():
    assert wind_direction_jp(None) == ""
    assert wind_direction_jp(0) == "北"
    assert wind_direction_jp(22.4) == "北"
    assert wind_direction_jp(22.5) == "北東"
    assert wind_direction_jp(45) == "北東"
    assert wind_direction_jp(90) == "東"
    assert wind_direction_jp(135) == "南東"
    assert wind_direction_jp(180) == "南"
    assert wind_direction_jp(225) == "南西"
    assert wind_direction_jp(270) == "西"
    assert wind_direction_jp(315) == "北西"
    assert wind_direction_jp(350) == "北"
    assert wind_direction_jp(360) == "北"


def test_WMO天気コードをアイコンと日本語ラベルに変換する():
    assert weather_label(0) == ("☀️", "快晴")
    assert weather_label(1) == ("🌤️", "晴れ")
    assert weather_label(2) == ("⛅", "一部曇り")
    assert weather_label(3) == ("☁️", "曇り")
    assert weather_label(45) == ("🌫️", "霧")
    assert weather_label(48) == ("🌫️", "霧")
    assert weather_label(51) == ("🌦️", "霧雨")
    assert weather_label(57) == ("🌦️", "霧雨")
    assert weather_label(61) == ("🌧️", "雨")
    assert weather_label(67) == ("🌧️", "雨")
    assert weather_label(71) == ("❄️", "雪")
    assert weather_label(77) == ("❄️", "雪")
    assert weather_label(80) == ("🌧️", "にわか雨")
    assert weather_label(82) == ("🌧️", "にわか雨")
    assert weather_label(85) == ("🌨️", "にわか雪")
    assert weather_label(86) == ("🌨️", "にわか雪")
    assert weather_label(95) == ("⛈️", "雷雨")
    assert weather_label(99) == ("⛈️", "雷雨")
    assert weather_label(None) == ("🌡️", "不明")
    assert weather_label(999) == ("🌡️", "不明")


def test_単一場の天気レスポンスdictを解釈する():
    captured = {}

    def fake_open(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        return _DummyResponse(
            {
                "current": {
                    "temperature_2m": 12.3,
                    "weather_code": 1,
                    "wind_speed_10m": 4.2,
                    "wind_direction_10m": 90,
                }
            }
        )

    got = fetch_weather([23, 99], opener=fake_open, timeout=3.0)

    assert captured["timeout"] == 3.0
    parsed = urlparse(captured["url"])
    qs = parse_qs(parsed.query)
    assert parsed.netloc == "api.open-meteo.com"
    assert qs["latitude"] == [str(VENUE_INFO[23][2])]
    assert qs["longitude"] == [str(VENUE_INFO[23][3])]
    assert qs["wind_speed_unit"] == ["ms"]
    assert qs["timezone"] == ["Asia/Tokyo"]
    assert got == {
        23: {
            "temp_c": 12.3,
            "weather_code": 1,
            "icon": "🌤️",
            "label": "晴れ",
            "wind_ms": 4.2,
            "wind_dir": "東",
        }
    }


def test_複数場の天気レスポンスlistを1回のリクエストで取得して解釈する():
    calls = []

    def fake_open(req, timeout):
        calls.append(req.full_url)
        return _DummyResponse(
            [
                {
                    "current": {
                        "temperature_2m": 8.5,
                        "weather_code": 0,
                        "wind_speed_10m": 2.1,
                        "wind_direction_10m": 0,
                    }
                },
                {
                    "current": {
                        "temperature_2m": 14.0,
                        "weather_code": 63,
                        "wind_speed_10m": 6.8,
                        "wind_direction_10m": 225,
                    }
                },
            ]
        )

    got = fetch_weather({24, 1}, opener=fake_open)

    assert len(calls) == 1
    qs = parse_qs(urlparse(calls[0]).query)
    assert qs["latitude"] == [f"{VENUE_INFO[1][2]},{VENUE_INFO[24][2]}"]
    assert qs["longitude"] == [f"{VENUE_INFO[1][3]},{VENUE_INFO[24][3]}"]
    assert got == {
        1: {
            "temp_c": 8.5,
            "weather_code": 0,
            "icon": "☀️",
            "label": "快晴",
            "wind_ms": 2.1,
            "wind_dir": "北",
        },
        24: {
            "temp_c": 14.0,
            "weather_code": 63,
            "icon": "🌧️",
            "label": "雨",
            "wind_ms": 6.8,
            "wind_dir": "南西",
        },
    }


def test_未知の場のみまたは空入力ではリクエストせず空辞書を返す():
    called = []
    assert fetch_weather([], opener=lambda req, timeout: called.append(req)) == {}
    assert fetch_weather([0, 25], opener=lambda req, timeout: called.append(req)) == {}
    assert called == []


def test_ネットワーク障害時は空辞書を返す():
    def fail_open(req, timeout):
        raise urllib.error.URLError("offline")

    assert fetch_weather([1, 23], opener=fail_open) == {}
