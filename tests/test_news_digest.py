from stock_analyzer.reporting.drop_alert import build_alert
from stock_analyzer.reporting.news_digest import (
    group_by_stock,
    merge_near_duplicates,
    only_updates,
    priority,
    score_event,
    similar,
    subject_news,
)


def _ev(ticker, kind, direction="positive", title=None, source="Some Blog", also=()):
    title = title or f"{ticker} {kind} {direction} headline"
    return {
        "ticker": ticker,
        "kind": kind,
        "direction": direction,
        "title": title,
        "what": title,
        "why": "",
        "source": source,
        "url": "https://x",
        "published": "2026-11-27",
        "also": list(also),
    }


def test_score_ranks_kind_direction_coverage_and_source():
    base = score_event(_ev("A", "regulatory"))
    assert score_event(_ev("A", "regulatory", "negative")) == base + 2
    assert score_event(_ev("A", "regulatory", source="Reuters")) == base + 1
    assert score_event(_ev("A", "regulatory", also=[{}] * 5)) == base + 3  # capped
    assert score_event(_ev("A", "other")) < score_event(_ev("A", "financing")) < base
    assert priority(score_event(_ev("A", "legal", "negative"))) == "high"
    assert priority(score_event(_ev("A", "other"))) == "low"


def test_near_duplicate_headlines_merge_into_the_better_one():
    a = _ev("NVDA", "regulatory", "negative", "Nvidia halts sales to Southeast Asia", "Reuters")
    b = _ev("NVDA", "other", "negative", "Nvidia halts chip sales to Southeast Asia")
    c = _ev("NVDA", "customer", title="LG takes its Nvidia robotics deal to Tennessee")
    assert similar(a["title"], b["title"]) and not similar(a["title"], c["title"])
    got = merge_near_duplicates([b, c, a])
    assert [e["title"] for e in got] == [a["title"], c["title"]]
    assert got[0]["also"][0]["title"] == b["title"]


def test_groups_are_per_stock_best_first_with_weight_as_tiebreak():
    events = [
        _ev("SPCX", "other", title="School lease deal"),
        _ev("TSLA", "milestone", title="Robotaxi area grows"),
        _ev("NVDA", "milestone", title="Plant groundbreaking"),
        _ev("SPCX", "regulatory", "negative", "FCC sets launch limits"),
    ]
    groups = group_by_stock(events, weights={"NVDA": 20.0, "TSLA": 5.0})
    assert [g.ticker for g in groups] == ["SPCX", "NVDA", "TSLA"]
    assert [e["title"] for e in groups[0].events] == ["FCC sets launch limits", "School lease deal"]
    assert groups[1].weight_pct == 20.0
    assert subject_news(groups, names=2) == "news: SPCX regulatory, NVDA milestone +2 more"


def test_alert_puts_decisions_before_news_and_condenses_minor_items():
    events = [
        _ev("NVDA", "legal", "negative", "Senator urges Nvidia board to cooperate", "Reuters"),
        _ev("NVDA", "other", title="Nvidia chips for sale in a Shanghai market"),
    ]
    subject, body = build_alert(
        [], [], [], events, weights={"NVDA": 18.4}, day_moves={"NVDA": -2.1}
    ) or ("", "")
    assert subject == "Holding alert: news: NVDA legal +1 more"
    assert "18.4% of portfolio" in body and "-2.1%" in body
    assert "Also (1):" in body and "1 high priority" in body
    assert body.index("Senator urges") < body.index("Shanghai market")


def test_materiality_moves_the_score_around_its_middle():
    base = score_event(_ev("A", "milestone"))
    assert score_event({**_ev("A", "milestone"), "materiality": 5}) == base + 2
    assert score_event({**_ev("A", "milestone"), "materiality": 3}) == base


def test_updates_on_an_emailed_story_are_condensed_unless_decisive():
    new = _ev("NVDA", "customer", title="Nvidia wins a big cloud order")
    probe = {**_ev("NVDA", "legal", "negative", "Senators question Nvidia accounting"),
             "story": "Huang probe", "update": True, "materiality": 3}  # fmt: skip
    again = {**_ev("NVDA", "legal", "negative", "Huang returns to Capitol Hill"),
             "story": "Huang probe", "update": True, "materiality": 4}  # fmt: skip
    subpoena = {**_ev("NVDA", "legal", "negative", "Nvidia subpoenaed by DOJ"),
                "story": "DOJ chip case", "update": True, "materiality": 5}  # fmt: skip
    (g,) = group_by_stock([probe, again, new, subpoena])
    # The two probe updates fold into one line, below the night's new stories.
    assert [(e["title"], e["priority"]) for e in g.events][-1] == (
        "Huang returns to Capitol Hill",
        "low",
    )
    assert len(g.events) == 3
    assert g.events[0]["title"] == "Nvidia subpoenaed by DOJ"  # a 5 stays in full
    alert = build_alert([], [], [], [probe, again, new, subpoena])
    assert alert is not None
    assert "update · Huang probe:" in alert[1]


def _update(ticker, title, story, materiality=3):
    return {**_ev(ticker, "legal", "negative", title, "Reuters", also=[{}, {}, {}]),
            "story": story, "update": True, "materiality": materiality}  # fmt: skip


def test_a_stock_with_only_updates_goes_after_any_new_story():
    # The Nvidia probe's follow-ups (negative, legal, four outlets) out-score
    # a minor new story but must not lead the email or its subject.
    probe = _update("NVDA", "Huang can't recall Megaspeed details", "Huang probe")
    lease = _ev("ARM", "other", title="Arm joins a CPU start-up's funding")
    groups = group_by_stock([probe, lease])
    assert score_event(probe) > score_event(lease)
    assert [g.ticker for g in groups] == ["ARM", "NVDA"]
    assert subject_news(groups) == "news: ARM other +1 more"
    # Within a stock, a minor new story comes before a condensed update.
    (g,) = group_by_stock([probe, {**lease, "ticker": "NVDA"}])
    assert [e["condensed"] for e in g.events] == [False, True]


def test_updates_alone_send_no_email_but_ride_along_with_other_news():
    probe = _update("NVDA", "Huang can't recall Megaspeed details", "Huang probe")
    again = _update("TSM", "TSMC says its US total is still $265B", "TSMC US investment")
    assert only_updates([probe, again])
    assert build_alert([], [], [], [probe, again]) is None
    assert subject_news(group_by_stock([probe, again])) == "news: 2 updates on earlier stories"
    # A decisive update (materiality 5) is shown in full and still sends.
    subpoena = _update("NVDA", "Nvidia subpoenaed by DOJ", "DOJ chip case", materiality=5)
    assert not only_updates([probe, subpoena])
    alert = build_alert([], [], [], [probe, subpoena])
    assert alert is not None and alert[0] == "Holding alert: news: NVDA legal +1 more"
