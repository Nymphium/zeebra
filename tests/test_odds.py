"""架空のオッズHTMLで、単勝・複勝・2連単・2連複の読み取りを確かめる。"""

import json

from zeebra.odds import parse_odds2tf, parse_oddstf, parse_page_deadline, save_snapshot

ODDSTF = """
<table>
<tbody><tr><th>艇</th><th>単勝</th></tr></tbody>
<tbody><tr><td>1</td><td class="oddsPoint">7.5</td></tr></tbody>
<tbody><tr><td>2</td><td class="oddsPoint">1.2</td></tr></tbody>
<tbody><tr><td>3</td><td class="oddsPoint">4.3</td></tr></tbody>
<tbody><tr><td>4</td><td class="oddsPoint">8.0</td></tr></tbody>
<tbody><tr><td>5</td><td class="oddsPoint">欠場</td></tr></tbody>
<tbody><tr><td>6</td><td class="oddsPoint">27.4</td></tr></tbody>
<tbody><tr><td>1</td><td class="oddsPoint">1.8-2.3</td></tr></tbody>
<tbody><tr><td>2</td><td class="oddsPoint">1.3-1.6</td></tr></tbody>
<tbody><tr><td>3</td><td class="oddsPoint">1.4-1.7</td></tr></tbody>
<tbody><tr><td>4</td><td class="oddsPoint">1.8-2.4</td></tr></tbody>
<tbody><tr><td>5</td><td class="oddsPoint">欠場</td></tr></tbody>
<tbody><tr><td>6</td><td class="oddsPoint">6.3-8.4</td></tr></tbody>
</table>
"""

ODDS2TF = """
<table>
<tbody><tr><td>info</td></tr></tbody>
<tbody>
<tr><td>2</td><td class="oddsPoint">10.5</td><td>1</td><td class="oddsPoint">16.0</td><td>1</td><td class="oddsPoint">26.0</td><td>1</td><td class="oddsPoint">25.5</td><td>1</td><td class="oddsPoint">欠場</td><td>1</td><td class="oddsPoint">200.0</td></tr>
<tr><td>3</td><td class="oddsPoint">14.0</td><td>3</td><td class="oddsPoint">4.7</td><td>2</td><td class="oddsPoint">5.6</td><td>2</td><td class="oddsPoint">12.6</td><td>2</td><td class="oddsPoint">欠場</td><td>2</td><td class="oddsPoint">129.7</td></tr>
<tr><td>4</td><td class="oddsPoint">20.7</td><td>4</td><td class="oddsPoint">9.4</td><td>4</td><td class="oddsPoint">7.7</td><td>3</td><td class="oddsPoint">15.3</td><td>3</td><td class="oddsPoint">欠場</td><td>3</td><td class="oddsPoint">161.3</td></tr>
<tr><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td>4</td><td class="oddsPoint">欠場</td><td>4</td><td class="oddsPoint">118.1</td></tr>
<tr><td>6</td><td class="oddsPoint">120.2</td><td>6</td><td class="oddsPoint">67.5</td><td>6</td><td class="oddsPoint">87.0</td><td>6</td><td class="oddsPoint">44.1</td><td>6</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td></tr>
</tbody>
<tbody>
<tr><td>2</td><td class="oddsPoint">9.0</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td>3</td><td class="oddsPoint">9.7</td><td>3</td><td class="oddsPoint">2.3</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td>4</td><td class="oddsPoint">15.6</td><td>4</td><td class="oddsPoint">6.5</td><td>4</td><td class="oddsPoint">3.2</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td>5</td><td class="oddsPoint">欠場</td><td></td><td></td><td></td><td></td></tr>
<tr><td>6</td><td class="oddsPoint">90.2</td><td>6</td><td class="oddsPoint">73.3</td><td>6</td><td class="oddsPoint">65.2</td><td>6</td><td class="oddsPoint">43.4</td><td>6</td><td class="oddsPoint">欠場</td><td></td><td></td></tr>
</tbody>
</table>
"""


def test_単勝と複勝のオッズを読み欠場を除く():
    got = parse_oddstf(ODDSTF)
    assert got["単勝"] == {"1": 7.5, "2": 1.2, "3": 4.3, "4": 8.0, "6": 27.4}
    assert got["複勝"] == {
        "1": [1.8, 2.3],
        "2": [1.3, 1.6],
        "3": [1.4, 1.7],
        "4": [1.8, 2.4],
        "6": [6.3, 8.4],
    }


def test_2連単と2連複のオッズを行列から組番号に対応づけて読む():
    got = parse_odds2tf(ODDS2TF)
    assert got["2連単"]["1-2"] == 10.5
    assert got["2連単"]["2-1"] == 16.0
    assert got["2連単"]["2-3"] == 4.7
    assert got["2連単"]["6-1"] == 200.0
    assert "5-1" not in got["2連単"]
    assert "1-5" not in got["2連単"]
    assert got["2連複"]["1-2"] == 9.0
    assert got["2連複"]["2-3"] == 2.3
    assert got["2連複"]["3-4"] == 3.2
    assert "1-5" not in got["2連複"]
    assert "5-6" not in got["2連複"]


def test_取得したオッズをJSONL形式で追記保存する(tmp_path):
    odds = {**parse_oddstf(ODDSTF), **parse_odds2tf(ODDS2TF)}
    path = save_snapshot(tmp_path, "20261229", 24, 1, odds, captured_at="2026-12-29T15:00:00+09:00")
    save_snapshot(tmp_path, "20261229", 24, 2, odds, captured_at="2026-12-29T15:25:00+09:00")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert path.name == "20261229.jsonl"
    assert [row["no"] for row in lines] == [1, 2]
    assert lines[0]["venue"] == 24
    assert lines[0]["odds"]["単勝"]["1"] == 7.5


def test_oddstfのHTMLから指定レースの締切予定時刻を読む():
    html = "<table><tr><th>締切予定時刻</th><td>15:10</td><td>15:40</td><td>16:12</td></tr></table>"
    assert parse_page_deadline(html, 1) == "15:10"
    assert parse_page_deadline(html, 3) == "16:12"
    assert parse_page_deadline(html, 4) is None
