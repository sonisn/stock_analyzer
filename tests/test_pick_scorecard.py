"""The daily email's six-month pick scorecard."""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import text

from stock_analyzer.db.repository import insert_candidate, insert_pick, insert_run
from stock_analyzer.db.session import exec_sql, get_session
from stock_analyzer.db.tables import CandidateOutcome
from stock_analyzer.discover.tracking.pick_scorecard import pick_scorecard
from stock_analyzer.ml.labels import label_candidates
from stock_analyzer.reporting.health import build_portfolio_health
from stock_analyzer.reporting.health_html import render_health_html
from tests.test_model_training import _panel


def _run(
    session,
    run_at: str,
    picks: list[str],
    others: tuple[str, ...] = (),
    scores: dict[str, float] | None = None,
    convictions: dict[str, tuple[int, float]] | None = None,
) -> int:
    run_id = insert_run(
        session,
        universe_size=1,
        survivors=1,
        picks=len(picks),
        opus_model="o",
        sonnet_model="s",
        cash_budget=None,
    )
    exec_sql(
        session,
        text("UPDATE runs SET run_at = :r WHERE id = :i"),
        params={"r": run_at, "i": run_id},
    )
    for ticker in [*picks, *others]:
        insert_candidate(
            session,
            run_id,
            ticker,
            passed_filter=True,
            fail_reasons=[],
            score=(scores or {}).get(ticker),
            score_components=None,
            score_breakdown=None,
            sources=[],
            conviction=0,
            sector=None,
            price=None,
        )
    for rank, ticker in enumerate(picks, 1):
        conv, agree = (convictions or {}).get(ticker, (None, None))
        insert_pick(
            session, run_id, rank=rank, ticker=ticker, conviction=conv, agreement_ratio=agree
        )
    return run_id


# One pool throughout, so the cohort labels are just months: the package's
# own era table names any month before 2026-09 as the May test runs.
ONE_UNIVERSE = ((date.min, "one universe"),)


def _outcome(session, run_id: int, ticker: str, ret: float, spy: float) -> None:
    session.add(
        CandidateOutcome(
            run_id=run_id,
            ticker=ticker,
            horizon_days=126,
            entry_date="x",
            exit_date="y",
            return_pct=ret,
            spy_return_pct=spy,
            excess_pct=ret - spy,
        )
    )


def test_cohorts_by_month_one_decision_per_ticker(tmp_path):
    db = str(tmp_path / "s.db")
    with get_session(db) as session:
        jan1 = _run(session, "2026-01-12T10:00:00", ["AAA", "BBB"])
        jan2 = _run(session, "2026-01-13T10:00:00", ["AAA"])  # same decision again
        feb = _run(session, "2026-02-10T10:00:00", ["CCC", "GONE"])
        _run(session, "2026-09-01T10:00:00", ["NEW"])
        _outcome(session, jan1, "AAA", 20.0, 5.0)
        _outcome(session, jan1, "BBB", -5.0, 5.0)
        _outcome(session, jan2, "AAA", 99.0, 5.0)
        _outcome(session, feb, "CCC", 8.0, 4.0)

    sc = pick_scorecard(db, today=date(2026, 9, 26), eras=ONE_UNIVERSE)

    jan, feb_row = sc["cohorts"]
    assert (jan["cohort"], jan["picks"]) == ("Jan 2026", 2)
    assert jan["excess_pct"] == 2.5 and jan["beat_spy"] == 0.5
    assert (feb_row["cohort"], feb_row["picks"], feb_row["excess_pct"]) == ("Feb 2026", 1, 4.0)
    assert sc["overall"]["picks"] == 3
    # Window closed with no price: counted, not dropped or left maturing.
    assert sc["unmeasured"] == ["GONE"]
    assert sc["maturing"] == 1 and date(2027, 2, 20) < sc["next_due"] < date(2027, 3, 10)


def test_labels_only_the_picks_including_six_months(tmp_path):
    db = str(tmp_path / "l.db")
    p = _panel(3, 300, signal=0)
    with get_session(db) as session:
        _run(session, p.close["date"][100].isoformat(), ["T0"], others=("T1",))

    assert label_candidates(db, fetch_panel=lambda t: p, only_picks=True) == 3
    with get_session(db) as session:
        rows = exec_sql(
            session,
            text("SELECT ticker, horizon_days FROM candidate_outcomes ORDER BY horizon_days"),
        ).all()
    assert [tuple(r) for r in rows] == [("T0", 21), ("T0", 63), ("T0", 126)]


def test_scorecard_renders_in_the_health_block():
    sc: dict[str, Any] = {
        "horizon": 126,
        "cohorts": [
            {
                "cohort": "May 2026",
                "picks": 22,
                "return_pct": 1.0,
                "spy_pct": 9.0,
                "excess_pct": -8.0,
                "beat_spy": 0.2,
            }
        ],
        "overall": None,
        "maturing": 18,
        "next_due": date(2027, 3, 22),
        "unmeasured": [],
    }
    health = build_portfolio_health({}, pick_scorecard=lambda: sc)
    body = render_health_html(health)
    assert "Scorecard: six months after each idea" in body and "Discover picks" in body
    assert "May 2026" in body and "-8.0%" in body
    assert "18 picks still inside the six months; next results around Mar 22" in body

    quiet = build_portfolio_health(
        {},
        pick_scorecard=lambda: {**sc, "cohorts": [], "maturing": 0, "next_due": None},
    )
    assert "Scorecard" not in render_health_html(quiet)


def test_picks_from_different_universes_are_never_blended():
    from datetime import date

    from stock_analyzer.discover.tracking.pick_scorecard import _summarize

    eras = ((date.min, "S&P 500"), (date(2026, 9, 27), "US >= $2B quality"))
    entries: list[tuple[str, date, float | None, float | None]] = [
        ("AAA", date(2026, 9, 20), 10.0, 4.0),
        ("BBB", date(2026, 9, 28), 2.0, 4.0),  # same month, new universe
        ("CCC", date(2026, 10, 5), 8.0, 4.0),
    ]
    card = _summarize(entries, horizon=126, today=date(2027, 6, 1), eras=eras)
    assert [c["cohort"] for c in card["cohorts"]] == [
        "Sep 2026 · S&P 500",
        "Sep 2026 · US >= $2B quality",
        "Oct 2026 · US >= $2B quality",
    ]
    assert card["overall"] is None
    assert [(o["cohort"], o["picks"], o["excess_pct"]) for o in card["overall_by_universe"]] == [
        ("All · S&P 500", 1, 6.0),
        ("All · US >= $2B quality", 2, 1.0),
    ]
    # Alone, an earlier universe is still named; today's needs no name.
    one = _summarize(entries[:1], horizon=126, today=date(2027, 6, 1), eras=eras)
    assert one["cohorts"][0]["cohort"] == "Sep 2026 · S&P 500" and one["overall_by_universe"] == []
    now = _summarize(entries[2:], horizon=126, today=date(2027, 6, 1), eras=eras)
    assert now["cohorts"][0]["cohort"] == "Oct 2026"


def test_picks_are_set_against_the_screens_own_choice(tmp_path, monkeypatch):
    from stock_analyzer.discover.tracking import pick_scorecard as ps

    monkeypatch.setattr(ps, "SCREEN_TOP", 2)
    db = str(tmp_path / "v.db")
    with get_session(db) as session:
        # The screen ranks TOP1/TOP2 first; the model picked LOW instead.
        run = _run(
            session,
            "2026-01-12T10:00:00",
            ["LOW"],
            others=("TOP1", "TOP2", "MID"),
            scores={"TOP1": 90, "TOP2": 80, "MID": 50, "LOW": 10},
        )
        later = _run(session, "2026-01-13T10:00:00", ["LOW"], others=("TOP1",))
        for t, ret in (("LOW", -2.0), ("TOP1", 12.0), ("TOP2", 6.0), ("MID", 0.0)):
            _outcome(session, run, t, ret, 2.0)
        _outcome(session, later, "TOP1", 50.0, 2.0)  # same month: not counted twice
        _run(session, "2026-01-14T10:00:00", [], others=("NOPICKS",), scores={"NOPICKS": 99})

    (row,) = pick_scorecard(db, today=date(2026, 9, 26), eras=ONE_UNIVERSE)["vs_screen"]
    assert row["cohort"] == "Jan 2026"
    assert (row["picks"]["picks"], row["picks"]["excess_pct"]) == (1, -4.0)
    assert (row["top"]["picks"], row["top"]["excess_pct"]) == (2, 7.0)
    # Every survivor of a run with picks, LOW included; not the pick-less run.
    assert (row["pool"]["picks"], row["pool"]["excess_pct"]) == (4, 2.0)


def test_calibration_splits_graded_picks_by_conviction_and_agreement(tmp_path):
    db = str(tmp_path / "c.db")
    with get_session(db) as session:
        run = _run(
            session,
            "2026-01-12T10:00:00",
            ["HI", "LO", "NONE"],
            convictions={"HI": (8, 1.0), "LO": (5, 1 / 3)},
        )
        _outcome(session, run, "HI", 10.0, 2.0)
        _outcome(session, run, "LO", -4.0, 2.0)
        _outcome(session, run, "NONE", 0.0, 2.0)

    cal = pick_scorecard(db, today=date(2026, 9, 26))["calibration"]
    assert cal["graded"] == 3
    assert [(r["group"], r["picks"], r["excess_pct"]) for r in cal["rows"]] == [
        ("Conviction 7+", 1, 8.0),
        ("Conviction under 7", 1, -6.0),
        ("All providers agreed", 1, 8.0),
        ("Split vote", 1, -6.0),
    ]


def test_screen_comparison_and_calibration_render():
    def c(excess, n):
        return {
            "cohort": "x",
            "picks": n,
            "return_pct": 0,
            "spy_pct": 0,
            "excess_pct": excess,
            "beat_spy": 0.5,
        }

    sc: dict[str, Any] = {
        "horizon": 126,
        "cohorts": [{**c(-8.0, 22), "cohort": "May 2026"}],
        "overall": None,
        "maturing": 0,
        "next_due": None,
        "unmeasured": [],
        "vs_screen": [
            {"cohort": "May 2026", "picks": c(-8.0, 22), "top": c(3.5, 60), "pool": None}
        ],
        "calibration": {"graded": 12, "rows": []},
    }
    body = render_health_html(build_portfolio_health({}, pick_scorecard=lambda: sc))
    assert "Picks vs the screen they came from" in body and "Screen top 10" in body
    assert "+3.5% <small>(50% of 60)</small>" in body
    assert "shown once 50 names are graded (12 so far)" in body

    rows = [{"group": "Conviction 7+", **c(4.0, 30)}, {"group": "Split vote", **c(-1.0, 25)}]
    sc["calibration"] = {"graded": 55, "rows": rows}
    body = render_health_html(build_portfolio_health({}, pick_scorecard=lambda: sc))
    assert "Does conviction mean anything?" in body and "Conviction 7+" in body


def test_every_analysed_name_is_graded_by_the_analysts_score(tmp_path):
    from stock_analyzer.db.tables import Scorecard
    from stock_analyzer.discover.tracking.pick_scorecard import analyst_score

    assert analyst_score("TICKER: ADI\nScore: 7\nOne-liner: x") == 7
    assert analyst_score("no score here") is None and analyst_score("Score: 42") is None
    db = str(tmp_path / "a.db")
    with get_session(db) as session:
        run = _run(session, "2026-01-12T10:00:00", ["HI"], others=("MID", "LO", "BLANK"))
        again = _run(session, "2026-01-20T10:00:00", [], others=("HI",))
        for run_id, t, score in ((run, "HI", 9), (run, "MID", 6), (run, "LO", 3), (again, "HI", 2)):
            session.add(
                Scorecard(run_id=run_id, ticker=t, analyst_text=f"TICKER: {t}\nScore: {score}")
            )
        session.add(Scorecard(run_id=run, ticker="BLANK", analyst_text=""))
        for t, ret in (("HI", 10.0), ("MID", 2.0), ("LO", -6.0), ("BLANK", 50.0)):
            _outcome(session, run, t, ret, 2.0)

    card = pick_scorecard(db, today=date(2026, 9, 26))["analyst"]
    # HI's second read the same month is the same decision; BLANK has no score.
    assert card["graded"] == 3
    assert [(r["group"], r["picks"], r["excess_pct"]) for r in card["rows"]] == [
        ("Scored 8-10", 1, 8.0),
        ("Scored 6-7", 1, 0.0),
        ("Scored 1-5", 1, -8.0),
    ]


def test_the_test_runs_are_named_as_such_even_when_they_are_all_that_is_graded():
    from stock_analyzer.discover.tracking.pick_scorecard import UNIVERSE_ERAS, _summarize

    may: list[tuple[str, date, float | None, float | None]] = [
        ("AAA", date(2026, 5, 12), 1.0, 4.0),
        ("BBB", date(2026, 6, 1), -2.0, 4.0),
    ]
    card = _summarize(may, horizon=126, today=date(2027, 6, 1), eras=UNIVERSE_ERAS)
    assert [c["cohort"] for c in card["cohorts"]] == [
        "May 2026 · test runs (news-sourced list)",
        "Jun 2026 · test runs (news-sourced list)",
    ]
    assert card["overall"]["cohort"] == "All · test runs (news-sourced list)"


def _bdays_between(start: date, end: date) -> list[date]:
    from datetime import timedelta

    days = (start + timedelta(days=n) for n in range((end - start).days + 1))
    return [d for d in days if d.weekday() < 5]


def test_maturing_picks_are_marked_to_date_beside_the_screen(tmp_path, monkeypatch):
    import polars as pl
    import pytest

    from stock_analyzer.discover.tracking import pick_scorecard as ps

    monkeypatch.setattr(ps, "SCREEN_TOP", 2)
    db = str(tmp_path / "m.db")
    with get_session(db) as session:
        _run(
            session,
            "2026-11-02T22:00:00",
            ["PICK"],
            others=("TOP", "MID", "STALE", "JUMP"),
            scores={"TOP": 90, "PICK": 50, "MID": 40, "STALE": 30, "JUMP": 20},
        )
    days = _bdays_between(date(2026, 11, 2), date(2026, 12, 10))

    def path(last: float, *, first: float = 100.0, until: date | None = None) -> pl.DataFrame:
        kept = [d for d in days if until is None or d <= until]
        values = [first] * (len(kept) - 1) + [last]
        return pl.DataFrame({"date": kept, "Close": values})

    jump = pl.DataFrame(
        {"date": days, "Close": [1.0 if d < date(2026, 11, 10) else 10.0 for d in days]}
    )
    # Today's bar is a few minutes of trading at the open, never the mark.
    opening = pl.DataFrame({"date": [date(2026, 12, 11)], "Close": [200.0]})
    series = {
        "SPY": pl.concat([path(110.0), opening]),  # +10% to the last close
        "PICK": path(121.0),  # +11 points over SPY
        "TOP": path(99.0),  # -11 points
        "MID": path(110.0),  # level with SPY
        "STALE": path(100.0, until=date(2026, 11, 20)),  # feed stopped: no end price
        "JUMP": jump,  # an unrecorded split, not a return
    }
    asked: list[tuple[list[str], date]] = []

    def closes(tickers: list[str], start: date) -> dict[str, pl.DataFrame]:
        asked.append((tickers, start))
        return {t: series[t] for t in tickers if t in series}

    eras = ((date.min, "today's universe"),)
    card = pick_scorecard(db, today=date(2026, 12, 11), eras=eras, closes=closes)
    assert asked == [(["JUMP", "MID", "PICK", "SPY", "STALE", "TOP"], date(2026, 11, 2))]
    interim = card["interim"]
    assert interim["as_of"] == date(2026, 12, 10)
    assert interim["next_due"] == card["next_due"]
    (row,) = interim["rows"]  # one month, so no "All" row repeating it
    assert row["cohort"] == "Nov 2026"
    assert row["picks"]["picks"] == 1 and row["picks"]["excess_pct"] == pytest.approx(11.0)
    assert row["top"]["picks"] == 2 and row["top"]["excess_pct"] == pytest.approx(0.0)
    # STALE and JUMP are left out rather than measured on a broken series.
    assert row["pool"]["picks"] == 3 and row["pool"]["excess_pct"] == pytest.approx(0.0)
    # Without the bar store (the quarterly review) there is no interim view.
    assert "interim" not in pick_scorecard(db, today=date(2026, 12, 11), eras=eras)


def test_the_interim_view_says_it_is_a_first_look_not_a_grade():
    def c(excess: float, n: int) -> dict[str, Any]:
        return {
            "cohort": "x",
            "picks": n,
            "return_pct": 0,
            "spy_pct": 0,
            "excess_pct": excess,
            "beat_spy": 0.5,
        }

    sc: dict[str, Any] = {
        "horizon": 126,
        "cohorts": [],
        "overall": None,
        "maturing": 34,
        "next_due": date(2027, 3, 13),
        "unmeasured": [],
        "interim": {
            "as_of": date(2026, 12, 10),
            "next_due": date(2027, 3, 13),
            "rows": [
                {"cohort": "Oct 2026", "picks": c(1.5, 5), "top": c(2.3, 10), "pool": c(4.4, 300)}
            ],
        },
    }
    body = render_health_html(build_portfolio_health({}, pick_scorecard=lambda: sc))
    assert "Not graded yet: the maturing picks so far" in body
    assert "Marked to the Dec 10 close" in body and "the first around Mar 13" in body
    assert "+4.4% <small>(50% of 300)</small>" in body


def test_a_price_that_multiplies_overnight_is_not_a_return(tmp_path):
    import polars as pl

    from stock_analyzer.data.frames import suspect_rise
    from stock_analyzer.ml.dataset import PricePanel

    assert suspect_rise([2.0, 9.9]) is None and suspect_rise([2.0, 10.0]) == 1
    assert suspect_rise([1.0, 1.1, None, float("nan"), 6.0]) == 4  # across a gap too
    assert suspect_rise([10.0, 1.0, 1.2]) is None  # a collapse is a result to keep

    p = _panel(3, 300, signal=0)
    # T0 is quoted 50x higher from bar 110 on: inside every window from bar 100.
    jumped = p.close.with_columns(
        pl.when(pl.int_range(pl.len()) >= 110)
        .then(pl.col("T0") * 50)
        .otherwise(pl.col("T0"))
        .alias("T0")
    )
    panel = PricePanel(jumped, p.high, p.volume, p.spy)
    db = str(tmp_path / "j.db")
    with get_session(db) as session:
        _run(session, p.close["date"][100].isoformat(), ["T0"], others=("T1",))

    assert label_candidates(db, fetch_panel=lambda t: panel, only_passed=True) == 3
    with get_session(db) as session:
        labelled = exec_sql(session, text("SELECT DISTINCT ticker FROM candidate_outcomes")).all()
    assert [r[0] for r in labelled] == ["T1"]
