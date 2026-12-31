"""公式サイトのレース結果ページを読み取り、買い目のあるレースの結果をJSONLで記録する。"""

import gzip
import json
import re
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

from zeebra import odds
from zeebra.odds import _CELL, _ROW, _TBODY, _text
from zeebra.predictions import load_predictions
from zeebra.schedule import JST, _page_time

_BOAT = re.compile(r'<span[^>]*class="[^"]*numberSet1_number[^"]*"[^>]*>\s*([1-6])\s*</span>')
_YEN = re.compile(r"(?:&yen;|¥)\s*([\d,]+)")
_KINDS = ("単勝", "複勝", "2連単", "2連複", "拡連複", "3連単", "3連複")


def _table(html, header):
    """header の見出しを持つ表の中身。なければ空。"""
    return next((t for t in html.split("</table>") if re.search(rf"<th[^>]*>\s*{header}\s*</th>", t)), "")


def parse_raceresult(html):
    """raceresult ページの 3着までの艇番、返還艇、券種ごとの100円あたりの払戻金を読む。

    払戻金が1件も読めないページ（発走前・確定前・中止）は ValueError にする。
    """
    payouts = {}
    for tbody in _TBODY.findall(_table(html, "勝式")):
        rows = _ROW.findall(tbody)
        cells = _CELL.findall(rows[0]) if rows else []
        kind = unicodedata.normalize("NFKC", _text(cells[0])) if cells else ""
        if kind not in _KINDS:
            continue
        for row in rows:
            boats, yen = _BOAT.findall(row), _YEN.search(row)
            if boats and yen:
                # 精算は組の完全一致で引くので、順不同の券種は買い目と同じ昇順にそろえる
                ticket = "-".join(sorted(boats) if kind in ("2連複", "拡連複", "3連複") else boats)
                payouts.setdefault(kind, {})[ticket] = int(yen[1].replace(",", ""))
    if not payouts:
        raise ValueError("払戻金が読めません（結果が出ていません）")
    finish = {}
    for row in _ROW.findall(_table(html, "着")):
        cells = [unicodedata.normalize("NFKC", _text(c)) for c in _CELL.findall(row)]
        if len(cells) >= 2 and cells[0] in ("1", "2", "3") and cells[1] in tuple("123456"):
            finish.setdefault(cells[0], []).append(int(cells[1]))
    return {
        "order": [boat for rank in "123" for boat in finish.get(rank, [])][:3],
        "void": sorted(map(int, _BOAT.findall(_table(html, "返還")))),
        "payouts": payouts,
    }


def fetch_result(day, venue, no, out_dir=Path("data/results")):
    """1レース分の結果を取得して <out_dir>/<day>.jsonl に追記し、追記した行を返す。

    生ページは読み取る前に <out_dir>/raw/<day>/ へ gzip で保存する。結果が出ていなければ行を書かずに ValueError にする。
    """
    body = odds._get(f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={int(no)}&jcd={int(venue):02d}&hd={day}")
    raw_dir = Path(out_dir) / "raw" / day
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{int(venue):02d}_{int(no):02d}_{datetime.now():%H%M%S}"
    (raw_dir / f"{stamp}_raceresult.html.gz").write_bytes(gzip.compress(body))
    record = {
        "captured_at": datetime.now(JST).isoformat(timespec="seconds"),
        "day": day,
        "venue": int(venue),
        "no": int(no),
        **parse_raceresult(body.decode("utf-8", "replace")),
    }
    with (Path(out_dir) / f"{day}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_results(directory, day):
    """その日の JSONL から (場, レース) → 結果の行を読む。同一レースは後勝ち。"""
    out = {}
    path = Path(directory) / f"{day}.jsonl"
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                if all(key in row for key in ("order", "void", "payouts")):
                    out[(int(row["venue"]), int(row["no"]))] = row
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return out


def _closes(row):
    """予測の行のレースの締切。分からなければ None。"""
    scheduled = row.get("scheduled_deadline")
    return _page_time(row["day"], row.get("page_deadline")) or (
        datetime.fromisoformat(scheduled) if scheduled else None
    )


def run_results(
    day,
    predictions_dir,
    out_dir,
    wait_minutes=10,
    retry_minutes=5,
    give_up_minutes=60,
    poll_seconds=60,
    gap_seconds=1.0,
    now=lambda: datetime.now(JST),
    wait=time.sleep,
    fetch=fetch_result,
    stop=None,
    once=False,
):
    """通知の対象で買い目のあるレースの結果を、締切の wait_minutes 分後から取る。

    取れなければ retry_minutes 分ごとに試し直し、締切の give_up_minutes 分後を過ぎたレースは取らない（None なら打ち切らない）。
    once なら1周で返る。そうでなければ stop が立つまで poll_seconds ごとに繰り返す。
    """
    retry_at, last_fetch = {}, None
    while True:
        done = load_results(out_dir, day)
        for (_, venue, no), row in load_predictions(predictions_dir, day=day).items():
            closes = _closes(row)
            if not row.get("picks") or (venue, no) in done or closes is None:
                continue
            started = now()
            if started < closes + timedelta(minutes=wait_minutes) or started < retry_at.get((venue, no), started):
                continue
            if give_up_minutes is not None and started > closes + timedelta(minutes=give_up_minutes):
                continue
            if last_fetch is not None and (rest := gap_seconds - (started - last_fetch).total_seconds()) > 0:
                # 停止の合図が立ったあとの stop.wait はすぐ返るので、間隔は time.sleep で空ける
                (time.sleep if stop is not None and stop.is_set() else wait)(rest)
            label = f"{day} v{venue:02d} {no}R"
            try:
                fetch(day, venue, no, out_dir=out_dir)
                print(f"result recorded {label}", flush=True)
            except Exception as err:  # noqa: BLE001 - 1レースの失敗で後続レースを止めない
                message = f"result not ready {label}" if isinstance(err, ValueError) else f"result error {label}: {err}"
                print(message, flush=True)
                retry_at[(venue, no)] = now() + timedelta(minutes=retry_minutes)
            last_fetch = now()
        if once or (stop is not None and stop.is_set()):
            return
        wait(poll_seconds)
