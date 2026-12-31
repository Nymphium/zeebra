"""日次予測ログ（JSONL）の保存と読み込み。締切前モデルが出した確率・買い目をそのまま残す。"""

import json
from datetime import datetime
from pathlib import Path

from zeebra.schedule import JST, notifiable


def save_prediction(
    directory,
    day,
    venue,
    no,
    win_probs,
    picks,
    *,
    train_end_day=None,
    train_races=None,
    captured_at=None,
    scheduled_deadline=None,
    page_deadline=None,
    notified=False,
    lead_minutes=5,
):
    """1レース分の締切前予測と買い目を日付ごとの JSONL に追記し、追記した行を返す。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "captured_at": captured_at or datetime.now(JST).isoformat(timespec="seconds"),
        "day": day,
        "venue": int(venue),
        "no": int(no),
        "scheduled_deadline": scheduled_deadline,
        "page_deadline": page_deadline,
        "lead_minutes": int(lead_minutes),
        "train_end_day": train_end_day,
        "train_races": int(train_races) if train_races is not None else None,
        "win_probs": [round(float(p), 6) for p in win_probs],
        "picks": picks,
        "notified": bool(notified),
    }
    with (directory / f"{day}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_predictions(directory, only_notifiable=True, day=None):
    """directory 配下の *.jsonl から (day(YYMMDD), venue, no) → 予測レコードを読む。同一レースは後勝ち。

    day（YYYYMMDD）を指定すると、その日のファイルだけを読む。
    """
    out = {}
    directory = Path(directory)
    if not directory.exists():
        return out
    for path in sorted(directory.glob(f"{day or '*'}.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    lead = int(row.get("lead_minutes", 5))
                    if only_notifiable and not notifiable(row, lead):
                        continue
                    day = row["day"][2:] if len(row["day"]) == 8 else row["day"]
                    out[(day, int(row["venue"]), int(row["no"]))] = row
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    return out
