"""Company news events for watched stocks, in the evening alert."""

from __future__ import annotations

import json
from datetime import date

from stock_analyzer.data import event_news as en
from stock_analyzer.reporting import event_watch as ew
from stock_analyzer.reporting import filing_alert as fa
from stock_analyzer.reporting.drop_alert import build_alert

from .test_filing_alert import EIGHTK, _filing
from .test_filing_reader import _client

TODAY = date(2026, 10, 12)

FEED = """<?xml version="1.0"?><rss><channel>
<item><title>FERC rejects Oklo complaint on PJM study cycle - Utility Dive</title>
 <link>https://news.google.com/a</link><pubDate>Fri, 10 Oct 2026 12:00:00 GMT</pubDate>
 <source url="https://www.utilitydive.com">Utility Dive</source></item>
<item><title>Is Oklo the Next Trillion-Dollar Stock? - The Motley Fool</title>
 <link>https://news.google.com/b</link><pubDate>Sat, 11 Oct 2026 12:00:00 GMT</pubDate>
 <source url="https://www.fool.com">The Motley Fool</source></item>
<item><title>Oklo signs power agreement with data center operator - Business Wire</title>
 <link>https://news.google.com/c</link><pubDate>Sat, 11 Oct 2026 13:00:00 GMT</pubDate>
 <source url="https://www.businesswire.com">Business Wire</source></item>
<item><title>Oklo inks data center power deal - Reuters</title>
 <link>https://news.google.com/d</link><pubDate>Sat, 11 Oct 2026 14:00:00 GMT</pubDate>
 <source url="https://www.reuters.com">Reuters</source></item>
<item><title>Oklo signs supply agreement in 2025 - Old News</title>
 <link>https://news.google.com/e</link><pubDate>Mon, 01 Sep 2026 12:00:00 GMT</pubDate>
 <source url="https://old.example">Old News</source></item>
<item><title>NuScale signs agreement with TVA - Reuters</title>
 <link>https://news.google.com/f</link><pubDate>Sat, 11 Oct 2026 12:00:00 GMT</pubDate>
 <source url="https://www.reuters.com">Reuters</source></item>
</channel></rss>"""


def test_event_headlines_stay_and_commentary_goes():
    for title in (
        "FERC rejects Oklo complaint seeking to reinstate project",
        "Oklo Gains NRC Approval for Aurora license application",
        "Oklo signs 500 MW power agreement with Switch",
        "Oklo Posts Its First Quarterly Revenue",
    ):
        assert en.looks_like_event(title), title
    for title in (
        "Is Oklo the Next Trillion-Dollar Stock?",
        "NuScale vs. Oklo: Which Nuclear Stock is the Better Buy Now",
        "Oklo Jumps 13%, NuScale Power Climbs 10%",
        "Canaccord reiterates Oklo stock Buy rating",
        "OKLO Hits a 52-Week Low",
        "Everything You Need to Know About Oklo's Strategy",
    ):
        assert not en.looks_like_event(title), title


def test_query_and_feed():
    assert en.company_query("Oklo Inc.") == '"Oklo"'
    assert en.company_query("REPUBLIC SERVICES, INC.") == '"REPUBLIC SERVICES"'
    assert en.company_query("ARM HOLDINGS PLC /UK") == '"ARM HOLDINGS"'
    assert en.company_query("Carlyle Group Inc.") == '"Carlyle Group"'
    assert en.company_query("KKR & Co. Inc. /DE/") == '"KKR"'
    items = en.parse_feed(FEED)
    assert items[0]["title"] == "FERC rejects Oklo complaint on PJM study cycle"
    assert items[0]["source"] == "Utility Dive" and items[0]["published"] == date(2026, 10, 10)
    assert en.parse_feed("not xml") == []


def _feed(monkeypatch, text=FEED):
    class R:
        def __init__(self, t):
            self.text = t

    urls = []
    monkeypatch.setattr(en._HTTP, "get", lambda url: urls.append(url) or R(text))
    return urls


def test_fetch_keeps_recent_events_naming_the_company(monkeypatch):
    urls = _feed(monkeypatch)
    got = en.fetch_events("Oklo Inc.", today=TODAY)
    assert "%22Oklo%22+when%3A3d" in urls[0]
    # Commentary, a month-old item and another company's news are dropped.
    assert [i["source"] for i in got] == ["Business Wire", "Reuters", "Utility Dive"]


READ = {
    "events": [
        {
            "i": 1,
            "same_as": [2],
            "kind": "customer",
            "direction": "positive",
            "what": "Oklo signed a power agreement with a data center operator.",
            "why": "A signed customer is a step toward revenue.",
        },
        {"i": 3, "same_as": [], "kind": "regulatory", "direction": "negative",
         "what": "FERC rejected Oklo's PJM complaint.", "why": "Grid access may be delayed."},
        {"i": 9, "kind": "other"},  # out of range: ignored
    ]
}  # fmt: skip


def test_new_events_are_read_once_and_repeats_grouped(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    _feed(monkeypatch)
    c = _client(tmp_path, [(json.dumps(READ), 0.0005)])
    c.db_path = db
    got = ew.new_watch_events(c, db, {"OKLO": "Oklo Inc."}, today=TODAY, model="z-ai/glm-5.3-flash")
    assert [(e["kind"], e["source"]) for e in got] == [
        ("customer", "Business Wire"),
        ("regulatory", "Utility Dive"),
    ]
    assert [a["source"] for a in got[0]["also"]] == ["Reuters"]
    sent = c._http.bodies[0]["messages"][1]["content"]  # ty: ignore[unresolved-attribute]
    assert "Company: Oklo Inc. (OKLO)" in sent and "3. [2026-10-10] Utility Dive" in sent

    # The next evening the same headlines are neither read nor sent again.
    again = _client(tmp_path, [])
    assert ew.new_watch_events(again, db, {"OKLO": "Oklo"}, today=TODAY, model="z-ai/m") == []
    assert again._http.bodies == []  # ty: ignore[unresolved-attribute]

    alert = build_alert([], [], [], got)
    assert alert is not None
    subject, body = alert
    # Grouped under one stock: the bad regulatory news outranks the customer.
    assert subject == "Holding alert: news: OKLO regulatory +1 more"
    assert "Company news" in body and "2 news items across 1 holding" in body
    assert body.index("FERC rejected") < body.index("signed a power agreement")
    assert "also <a" in body and "open the link before acting" in body


def test_watched_companies_get_their_press_release_8ks(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(
        fa, "filings_since", lambda t, since, forms=(): [_filing("8-K", "k9", ["8.01"])]
    )
    monkeypatch.setattr(fa, "fetch_filing_text", lambda url: "Oklo announces a customer.")
    monkeypatch.setattr(fa, "exhibit_99_text", lambda f: "Press release")
    # Not watched: an 8.01 alone is routine.
    c = _client(tmp_path, [])
    assert fa.new_holding_filings(c, db, ["ABC"], today=TODAY, model="z-ai/m") == []
    c = _client(tmp_path, [(json.dumps(EIGHTK), 0.004)])
    c.db_path = db
    got = fa.new_holding_filings(
        c, db, ["ABC"], today=TODAY, model="z-ai/m", watched=frozenset({"ABC"})
    )
    assert [i["filing"]["accession"] for i in got] == ["k9"]
    assert fa.subject_part(got[0]) == "ABC 8-K (other event)"


def test_unreadable_reply_leaves_headlines_for_tomorrow(tmp_path, monkeypatch):
    """A thinking model that spends its output on reasoning returns nothing;
    that is not "no events" — the headlines must be read again tomorrow."""
    db = str(tmp_path / "t.db")
    _feed(monkeypatch)
    empty = _client(tmp_path, [("", 0.001)])
    empty.db_path = db
    assert ew.new_watch_events(empty, db, {"OKLO": "Oklo Inc."}, today=TODAY, model="x/m") == []
    retry = _client(tmp_path, [(json.dumps(READ), 0.0005)])
    retry.db_path = db
    got = ew.new_watch_events(retry, db, {"OKLO": "Oklo Inc."}, today=TODAY, model="x/m")
    assert [e["kind"] for e in got] == ["customer", "regulatory"]


def test_watched_companies_add_held_companies_not_funds():
    from types import SimpleNamespace

    from stock_analyzer.cli.evening import watched_companies

    titles = {
        "OKLO": "Oklo Inc.",
        "NVDA": "NVIDIA CORP",
        "SPY": "SPDR S&P 500 ETF TRUST",
        "QQQM": "Invesco NASDAQ 100 Index Fund",
    }
    held = ["NVDA", "OKLO", "SPY", "QQQM", "VOO", "SPAXX"]
    on = SimpleNamespace(event_watch_tickers=("OKLO",), event_watch_holdings=True)
    off = SimpleNamespace(event_watch_tickers=("OKLO",), event_watch_holdings=False)
    assert watched_companies(on, held, titles) == {  # ty: ignore[invalid-argument-type]
        "OKLO": "Oklo Inc.",
        "NVDA": "NVIDIA CORP",
    }
    assert watched_companies(off, held, titles) == {"OKLO": "Oklo Inc."}  # ty: ignore[invalid-argument-type]


def test_news_from_earlier_evenings_is_not_sent_again(tmp_path, monkeypatch):
    """Day 1 emails the Oklo customer and the FERC ruling. Day 2's feed has
    the FERC story from before day 1's run, the customer story reworded by
    another outlet, and one new event: only the new one is read and sent,
    and the model is told what was already reported."""
    from datetime import timedelta

    db = str(tmp_path / "t.db")
    _feed(monkeypatch)
    c = _client(tmp_path, [(json.dumps(READ), 0.0005)])
    c.db_path = db
    assert len(ew.new_watch_events(c, db, {"OKLO": "Oklo Inc."}, today=TODAY, model="z-ai/m")) == 2

    day2 = TODAY + timedelta(days=1)
    feed2 = """<?xml version="1.0"?><rss><channel>
<item><title>FERC rejects Oklo PJM complaint, filing shows - Platts</title>
 <link>https://news.google.com/g</link><pubDate>Fri, 10 Oct 2026 18:00:00 GMT</pubDate>
 <source url="https://platts.com">Platts</source></item>
<item><title>Oklo signs power agreement with data center operator, report says - Axios</title>
 <link>https://news.google.com/h</link><pubDate>Mon, 12 Oct 2026 20:00:00 GMT</pubDate>
 <source url="https://axios.com">Axios</source></item>
<item><title>Oklo receives NRC approval for Aurora license - Reuters</title>
 <link>https://news.google.com/i</link><pubDate>Tue, 13 Oct 2026 12:00:00 GMT</pubDate>
 <source url="https://reuters.com">Reuters</source></item>
</channel></rss>"""
    _feed(monkeypatch, feed2)
    read2 = {"events": [{"i": 1, "kind": "regulatory", "direction": "positive",
                         "what": "Oklo got NRC approval.", "why": "A licensing step."}]}  # fmt: skip
    c2 = _client(tmp_path, [(json.dumps(read2), 0.0005)])
    c2.db_path = db
    got = ew.new_watch_events(c2, db, {"OKLO": "Oklo Inc."}, today=day2, model="z-ai/m")
    assert [e["title"] for e in got] == ["Oklo receives NRC approval for Aurora license"]
    sent = c2._http.bodies[0]["messages"][1]["content"]  # ty: ignore[unresolved-attribute]
    assert "Already reported" in sent and "Oklo signed a power agreement" in sent
    assert "Today: 2026-10-13" in sent
    assert "Platts" not in sent and "Axios" not in sent  # dropped before the model


def test_repeat_check_matches_title_or_summary():
    recent = [{"published": "2026-11-25", "title": "US authorizes SpaceX to deploy 1 million "
               "satellites for data centers", "what": "SpaceX won approval for 1M satellites."}]  # fmt: skip
    assert ew.is_repeat(
        {"title": "US authorizes SpaceX to deploy 1 million satellites for AI data centers"},
        recent,
    )
    assert not ew.is_repeat({"title": "SpaceX to launch classified satellites"}, recent)


def test_minor_events_are_read_but_not_sent_and_ratings_are_stored(tmp_path, monkeypatch):
    from sqlmodel import select

    from stock_analyzer.db.session import get_session
    from stock_analyzer.db.tables import WatchNews

    db = str(tmp_path / "t.db")
    _feed(monkeypatch)
    read = {"events": [
        {"i": 1, "same_as": [2], "kind": "customer", "direction": "positive", "materiality": 4,
         "what": "Oklo signed a power agreement.", "why": "A customer."},
        {"i": 3, "kind": "regulatory", "direction": "negative", "materiality": 2,
         "what": "FERC rejected a complaint.", "why": "Minor."},
    ]}  # fmt: skip
    c = _client(tmp_path, [(json.dumps(read), 0.0005)])
    c.db_path = db
    got = ew.new_watch_events(c, db, {"OKLO": "Oklo Inc."}, today=TODAY, model="z-ai/m")
    assert [e["kind"] for e in got] == ["customer"]
    with get_session(db) as s:
        rows = {r.source: r for r in s.exec(select(WatchNews)).all()}
        assert rows["Business Wire"].materiality == 4
        assert rows["Business Wire"].direction == "positive"
        assert rows["Business Wire"].also_sources == "Reuters"
        assert rows["Utility Dive"].event is False  # read, stored, never re-read


def test_a_missing_rating_never_silences_the_watch():
    assert ew._materiality(None) == ew.MIN_MATERIALITY
    assert ew._materiality("9") == 5 and ew._materiality(0) == 1


def test_a_story_under_another_stock_is_not_sent_twice(tmp_path, monkeypatch):
    """Tonight SPCX's feed carries the merger and so does TSLA's: TSLA's
    copy is a repeat and never reaches the model; the earlier evening's
    SPCX event naming Tesla is shown to TSLA's reader as already reported."""
    from stock_analyzer.db.session import get_session
    from stock_analyzer.db.tables import WatchNews

    db = str(tmp_path / "t.db")
    with get_session(db) as s:
        s.add(WatchNews(key="k1", ticker="SPCX", published="2026-10-09", read_on="2026-10-09",
                        title="SpaceX and Tesla close in on merger", event=True, kind="other",
                        what="SpaceX and Tesla are closing in on a merger.",
                        story="Tesla-SpaceX merger"))  # fmt: skip
        s.commit()
    feed = """<?xml version="1.0"?><rss><channel>
<item><title>Tesla and SpaceX committees aim to finalize merger by Christmas - CNBC</title>
 <link>https://news.google.com/m</link><pubDate>Mon, 12 Oct 2026 12:00:00 GMT</pubDate>
 <source url="https://cnbc.com">CNBC</source></item>
<item><title>Tesla signs supply agreement with Ohio plant - Reuters</title>
 <link>https://news.google.com/o</link><pubDate>Mon, 12 Oct 2026 13:00:00 GMT</pubDate>
 <source url="https://reuters.com">Reuters</source></item>
</channel></rss>"""
    _feed(monkeypatch, feed)
    spcx = {"events": [{"i": 1, "kind": "other", "direction": "positive", "materiality": 4,
                        "story": "Tesla-SpaceX merger", "update": False,
                        "what": "Tesla and SpaceX committees aim to finalize a merger by Christmas.",
                        "why": "A merger."}]}  # fmt: skip
    tsla = {"events": [{"i": 1, "kind": "milestone", "direction": "positive", "materiality": 3,
                        "story": "Ohio factory", "what": "Tesla opened an Ohio factory.",
                        "why": "Capacity."}]}  # fmt: skip
    c = _client(tmp_path, [(json.dumps(spcx), 0.0005), (json.dumps(tsla), 0.0005)])
    c.db_path = db
    got = ew.new_watch_events(
        c, db, {"SPCX": "SpaceX", "TSLA": "Tesla, Inc."}, today=TODAY, model="z-ai/m"
    )
    assert [(e["ticker"], e["story"]) for e in got] == [
        ("SPCX", "Tesla-SpaceX merger"),
        ("TSLA", "Ohio factory"),
    ]
    # SPCX's story label matches the one reported earlier: an update.
    assert got[0]["update"] is True
    sent = c._http.bodies[1]["messages"][1]["content"]  # ty: ignore[unresolved-attribute]
    assert "(Tesla-SpaceX merger) SpaceX and Tesla are closing in" in sent
    assert "Christmas" not in sent.split("Headlines:")[1]  # TSLA's copy dropped as a repeat


def test_about_picks_events_naming_the_company():
    events = [
        {"ticker": "SPCX", "title": "Tesla and SpaceX merger talks", "what": ""},
        {"ticker": "NVDA", "title": "Nvidia earnings", "what": ""},
        {"ticker": "TSLA", "title": "Cybercab launch", "what": ""},
        {"ticker": "GOOGL", "title": "Alphabet stake in TSLA rival", "what": ""},
    ]
    got = [e["ticker"] for e in ew.about(events, "TSLA", "Tesla, Inc.")]
    assert got == ["SPCX", "TSLA", "GOOGL"]
