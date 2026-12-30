"""架空のオッズHTMLで、単勝・複勝・2連単・2連複の読み取りと、取得から保存までを確かめる。"""

import gzip
import json
import re

import pytest

from zeebra.odds import check_odds, fetch_odds, parse_odds2tf, parse_oddstf, parse_page_deadline, save_snapshot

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
    first = save_snapshot(tmp_path, "20261229", 24, 1, odds, captured_at="2026-12-29T15:00:00+09:00")
    save_snapshot(tmp_path, "20261229", 24, 2, odds, captured_at="2026-12-29T15:25:00+09:00")
    lines = [json.loads(line) for line in (tmp_path / "20261229.jsonl").read_text().splitlines()]
    assert lines[0] == first
    assert [row["no"] for row in lines] == [1, 2]
    assert lines[0]["venue"] == 24
    assert lines[0]["odds"]["単勝"]["1"] == 7.5


def test_oddstfのHTMLから指定レースの締切予定時刻を読む():
    html = "<table><tr><th>締切予定時刻</th><td>15:10</td><td>15:40</td><td>16:12</td></tr></table>"
    assert parse_page_deadline(html, 1) == "15:10"
    assert parse_page_deadline(html, 3) == "16:12"
    assert parse_page_deadline(html, 4) is None


DEADLINES = "<table><tbody><tr><td>締切予定時刻</td><td>15:10</td><td>15:40</td></tr></tbody></table>"
# 発売前の実ページ（2026-12-30 鳴門 1R を当日 0:17 に取得）と同じ形。オッズ欄がなく、締切予定の行だけがある
NOT_ON_SALE = DEADLINES + '<h3 class="title12_title is-type1">※ データはありません。</h3>'


def serve(monkeypatch, oddstf, odds2tf):
    """boatrace.jp の代わりに、ページ名ごとに決めた内容を返す。返した内容をページ名から引ける dict を返す。"""
    pages = {"oddstf": oddstf.encode(), "odds2tf": odds2tf.encode()}
    monkeypatch.setattr("zeebra.odds._get", lambda url: pages[re.search(r"/(\w+)\?", url)[1]])
    return pages


def raw_pages(out_dir, day):
    """保存された生ページを、ページ名 → 展開した内容で返す。"""
    return {p.name.split("_")[-1]: gzip.decompress(p.read_bytes()) for p in (out_dir / "raw" / day).iterdir()}


def test_取得した2ページを生のままgzipで残し保存した行を返す(tmp_path, monkeypatch):
    pages = serve(monkeypatch, DEADLINES + ODDSTF, ODDS2TF)
    row = fetch_odds("20261229", 24, 1, out_dir=tmp_path, sleep=0, scheduled_deadline="2026-12-29T15:17:00+09:00")
    assert raw_pages(tmp_path, "20261229") == {
        "oddstf.html.gz": pages["oddstf"],
        "odds2tf.html.gz": pages["odds2tf"],
    }
    assert all(re.fullmatch(r"24_01_\d{6}_odds2?tf\.html\.gz", p.name) for p in (tmp_path / "raw/20261229").iterdir())
    assert (row["day"], row["venue"], row["no"]) == ("20261229", 24, 1)
    assert (row["scheduled_deadline"], row["page_deadline"]) == ("2026-12-29T15:17:00+09:00", "15:10")
    assert row["odds"]["単勝"]["1"] == 7.5
    assert row["odds"]["2連複"]["2-3"] == 2.3
    assert [json.loads(line) for line in (tmp_path / "20261229.jsonl").read_text().splitlines()] == [row]


def test_発売前でオッズ欄のないページは行を書かず生ページと締切予定を残す(tmp_path, monkeypatch):
    pages = serve(monkeypatch, NOT_ON_SALE, NOT_ON_SALE)
    with pytest.raises(ValueError) as error:
        fetch_odds("20261230", 14, 1, out_dir=tmp_path, sleep=0)
    assert error.value.page_deadline == "15:10"
    assert raw_pages(tmp_path, "20261230") == {
        "oddstf.html.gz": pages["oddstf"],
        "odds2tf.html.gz": pages["odds2tf"],
    }
    assert not (tmp_path / "20261230.jsonl").exists()


def test_検算に通らないオッズは行を書かず生ページを残す(tmp_path, monkeypatch):
    # 本命の2号艇(1.2倍)が読めないと、単勝の逆数の合計は 1/7.5+1/4.3+1/8.0+1/27.4 = 0.53 しかない
    without_favorite = ODDSTF.replace('<td class="oddsPoint">1.2</td>', '<td class="oddsPoint">0.0</td>')
    serve(monkeypatch, DEADLINES + without_favorite, ODDS2TF)
    with pytest.raises(ValueError, match="単勝"):
        fetch_odds("20261229", 24, 1, out_dir=tmp_path, sleep=0)
    assert len(raw_pages(tmp_path, "20261229")) == 2
    assert not (tmp_path / "20261229.jsonl").exists()


def consistent_odds(**replaced):
    """架空のページから読んだ、検算に通るオッズ。逆数の合計は手計算で 単勝 1.36、2連単 1.21、2連複 1.24。"""
    return {**parse_oddstf(ODDSTF), **parse_odds2tf(ODDS2TF), **replaced}


@pytest.mark.parametrize(
    "win",
    [
        {"1": 3.1, "2": 1.6, "3": 12.2, "4": 8.2, "6": 5.2},  # 5号艇が欠場した実ページ(2026-12-26 福岡 6R)。合計 1.34
        {"1": 1.0},  # 1艇にすべての票が集まり元返し。合計 1.00
        {"1": 1.0, "2": 7.5, "3": 7.5},  # 票の8割が1艇(0.94倍→1.0倍)、残りが1割ずつ(7.5倍)。合計 1.27
        {"1": 1.0, "2": 2.3},  # 票の68.2%(1.0997倍→1.0倍)と31.8%(2.358倍→2.3倍)。切り捨てで最も膨らむ形。合計 1.43
    ],
)
def test_払戻率75パーセントで成り立つオッズは検算に通る(win):
    check_odds(consistent_odds(単勝=win))


@pytest.mark.parametrize(
    "win",
    [
        {},  # 票がまだない
        {"1": 2.0, "2": 4.0},  # 合計 0.75。本命を読み落としている
        {"1": 1.1},  # 合計 0.91。1艇だけに票があるなら元返しの 1.0 倍になるはず
        {"1": 1.0, "2": 2.0},  # 合計 1.50。1.0倍には票の68.2%超、2.0倍には35.7%超が要り、足して100%を超える
        {"1": 1.0, "2": 1.9, "3": 3.2, "4": 3.7, "6": 1.0},  # 合計 3.11。複勝の下限を単勝として読んだ形
    ],
)
def test_払戻率75パーセントで成り立たない単勝オッズは検算で弾く(win):
    with pytest.raises(ValueError, match="単勝"):
        check_odds(consistent_odds(単勝=win))


@pytest.mark.parametrize("kind", ["2連単", "2連複"])
def test_2連単と2連複も券種ごとに検算する(kind):
    with pytest.raises(ValueError, match=kind):
        check_odds(consistent_odds(**{kind: {}}))
    tables = parse_odds2tf(ODDS2TF)
    both = {**tables["2連単"], **{f"複{key}": value for key, value in tables["2連複"].items()}}
    with pytest.raises(ValueError, match=kind):  # 2連単と2連複の表を1つの券種として読むと、合計 1.21+1.24 = 2.45
        check_odds(consistent_odds(**{kind: both}))
