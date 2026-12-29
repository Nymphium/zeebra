"""BOATRACE公式サイトのオッズページ(単勝・複勝・2連単・2連複)を読み取り、JSONLで記録する。"""

import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

_TBODY = re.compile(r"<tbody[^>]*>(.*?)</tbody>", re.DOTALL)
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL)
_ODDS_POINT = re.compile(r'<td[^>]*class="[^"]*oddsPoint[^"]*"[^>]*>(.*?)</td>', re.DOTALL)
_TAG = re.compile(r"<[^>]+>")


def _text(fragment):
    return _TAG.sub("", fragment).strip()


def _parse_single(value):
    try:
        v = float(value)
    except ValueError:
        return None
    return v if v > 0 else None


def _parse_range(value):
    parts = value.split("-")
    if len(parts) != 2:
        return None
    lo, hi = _parse_single(parts[0]), _parse_single(parts[1])
    return [lo, hi] if lo is not None and hi is not None else None


def parse_oddstf(html):
    """oddstf ページの単勝・複勝オッズを読む。欠場などは除く。"""
    points = [_text(m) for tb in _TBODY.findall(html) for m in _ODDS_POINT.findall(tb)]
    if len(points) < 12:
        raise ValueError(f"oddstf のオッズ件数が足りません: {len(points)}")
    win = {str(b): v for b, s in enumerate(points[:6], 1) if (v := _parse_single(s)) is not None}
    place = {str(b): v for b, s in enumerate(points[6:12], 1) if (v := _parse_range(s)) is not None}
    return {"単勝": win, "複勝": place}


def _parse_matrix(tbody):
    out = {}
    for row in _ROW.findall(tbody):
        cells = [_text(c) for c in _CELL.findall(row)]
        for col in range(0, len(cells) - 1, 2):
            second, raw = cells[col], cells[col + 1]
            if not second.isdigit() or not (1 <= int(second) <= 6):
                continue
            v = _parse_single(raw)
            if v is not None:
                out[f"{col // 2 + 1}-{second}"] = v
    return out


def parse_odds2tf(html):
    """odds2tf ページの2連単・2連複オッズを読む。欠場などは除く。"""
    tbodies = [tb for tb in _TBODY.findall(html) if _ODDS_POINT.search(tb)]
    if len(tbodies) < 2:
        raise ValueError(f"odds2tf のオッズ表が足りません: {len(tbodies)}")
    return {"2連単": _parse_matrix(tbodies[0]), "2連複": _parse_matrix(tbodies[1])}


def save_snapshot(directory, day, venue, no, odds, captured_at=None):
    """1レース分のオッズを日付ごとの JSONL ファイルに追記する。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "captured_at": captured_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "day": day,
        "venue": int(venue),
        "no": int(no),
        "odds": odds,
    }
    path = directory / f"{day}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def fetch_odds(day, venue, no, out_dir=Path("data/odds"), sleep=2.0):
    """1レース分の単勝・複勝・2連単・2連複オッズを取得し JSONL に追記する。"""
    base = "https://www.boatrace.jp/owpc/pc/race"
    query = f"rno={int(no)}&jcd={int(venue):02d}&hd={day}"
    odds = parse_oddstf(_get(f"{base}/oddstf?{query}"))
    time.sleep(sleep)
    odds.update(parse_odds2tf(_get(f"{base}/odds2tf?{query}")))
    return save_snapshot(out_dir, day, venue, no, odds)
