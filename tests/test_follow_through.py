"""The weekly email's follow-up on the latest rebalance plan."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from stock_analyzer.db.session import get_session
from stock_analyzer.db.tables import Suggestion
from stock_analyzer.reporting.follow_through import (
    follow_through,
    latest_plan,
    plan_follow_through,
    planned_size,
)
from stock_analyzer.reporting.health import build_portfolio_health
from stock_analyzer.reporting.health_html import render_health_html

PLAN_DAY = date(2026, 3, 7)
CORE = {"VOO", "FXAIX"}


@pytest.mark.parametrize(
    ("detail", "size"),
    [
        ("25% — 42 shares (~$4,200) in an IRA", (42.0, 4200.0)),
        ("~$9,300 (31 shares) in an IRA", (31.0, 9300.0)),
        ("~58 shares, ~$2,700 in an IRA", (58.0, 2700.0)),
        ("~$7,400 after buying back the call (~121-126 shares)", (121.0, 7400.0)),
        ("20% — 1 share (~$47)", (1.0, 47.0)),
        ("~$12,000 in an IRA (cut from: ~$15,000)", (None, 12000.0)),
        ("", (None, None)),
    ],
)
def test_the_planned_size_is_read_from_the_plan_line(detail: str, size: tuple) -> None:
    assert planned_size(detail) == size


def _trade(kind: str, ticker: str, day: str, units: float, amount: float, **kw: Any) -> dict:
    return {
        "type": kind,
        "trade_date": day,
        "units": units,
        "amount": amount,
        "price": abs(amount / units) if units else None,
        "symbol": {"symbol": ticker},
        "option_symbol": kw.get("option"),
    }


def test_each_action_is_measured_against_the_plan_from_the_trades_since() -> None:
    plan: list[dict[str, Any]] = [
        {"action": "TRIM", "ticker": "AAA", "detail": "40 shares (~$4,000)", "units_held": 200},
        {"action": "BUY", "ticker": "VOO", "detail": "~$10,000 in an IRA", "units_held": 0},
        {"action": "ADD", "ticker": "BBB", "detail": "~$2,000 (20 shares)", "units_held": 10},
        {"action": "SELL", "ticker": "CCC", "detail": "exit", "units_held": 30},
        {"action": "SELL_PUT", "ticker": "DDD", "detail": "1 contract", "units_held": 0},
        {"action": "WRITE_CALL", "ticker": "EEE", "detail": "1 contract", "units_held": 100},
    ]
    trades = [
        _trade("SELL", "AAA", "2026-03-09", 40, 4100),
        # The core bought in an equivalent fund counts toward the core line.
        _trade("BUY", "FXAIX", "2026-03-10", 30, -6000),
        # Before the plan, and a reinvested dividend: neither is acting on it.
        _trade("BUY", "BBB", "2026-03-02", 20, -2000),
        _trade("REI", "BBB", "2026-03-12", 0.3, -30),
        _trade("SELL", "CCC", "2026-03-11", 30, 900),
        _trade("SELL", "DDD", "2026-03-10", -1, 150, option={"ticker": "DDD   260417P00050000"}),
        # A call sold on another stock is not this plan's call.
        _trade("SELL", "ZZZ", "2026-03-10", -1, 90, option={"ticker": "ZZZ   260417C00050000"}),
    ]
    got = {
        a["ticker"]: (a["status"], a["progress"])
        for a in follow_through(plan, trades, since=PLAN_DAY, core_names=CORE)
    }
    assert got == {
        "AAA": ("done", "sold 40 of 40 shares"),
        "VOO": ("partly", "bought $6,000 of ~$10,000 (in FXAIX)"),
        "BBB": ("not yet", ""),
        "CCC": ("done", "sold 30 of 30 shares"),  # a full exit: what was held
        "DDD": ("done", "sold 1 contract(s)"),
        "EEE": ("not yet", ""),
    }


def _suggest(session, day: str, run_id: int | None, action: str, ticker: str) -> None:
    session.add(
        Suggestion(
            suggested_on=day,
            source="rebalance",
            action=action,
            ticker=ticker,
            detail="~$1,000",
            units_held=0.0,
            run_id=run_id,
        )
    )


def test_only_the_newest_plan_is_followed(tmp_path, monkeypatch) -> None:
    from stock_analyzer.data import activity_ledger

    db = str(tmp_path / "f.db")
    assert latest_plan(db) == {}
    with get_session(db) as session:
        _suggest(session, "2026-01-03", 7, "BUY", "OLD")
        _suggest(session, "2026-03-07", 9, "BUY", "NEW")
        _suggest(session, "2026-03-07", 9, "TRIM", "TWO")
        session.add(
            Suggestion(suggested_on="2026-03-09", source="daily", action="SELL", ticker="DAILY")
        )
    plan = latest_plan(db)
    assert plan["day"] == PLAN_DAY and plan["run_id"] == 9
    assert [a["ticker"] for a in plan["actions"]] == ["NEW", "TWO"]

    asked: list[date | None] = []

    def ledger(db_path: str, *, start: date | None = None) -> dict[str, list[dict]]:
        asked.append(start)
        return {"An account": [_trade("BUY", "NEW", "2026-03-08", 10, -1000)]}

    monkeypatch.setattr(activity_ledger, "ledger_activities", ledger)
    followed = plan_follow_through(db, core_fund="VOO")
    assert asked == [PLAN_DAY]
    assert [(a["ticker"], a["status"]) for a in followed["actions"]] == [
        ("NEW", "done"),
        ("TWO", "not yet"),
    ]


def test_the_plan_renders_as_a_record_not_a_reminder() -> None:
    actions = [
        {"action": "TRIM", "ticker": "AAA", "detail": "40 shares", "status": "done"},
        {"action": "SELL_PUT", "ticker": "DDD", "detail": "1 contract", "status": "not yet"},
        {"action": "BUY", "ticker": "VOO", "detail": "~$10,000 " + "x" * 200, "status": "partly"},
    ]
    for a in actions:
        a["progress"] = "sold 40 of 40 shares" if a["status"] == "done" else ""
    ft = {"day": PLAN_DAY, "actions": actions}
    body = render_health_html(build_portfolio_health({}, follow_through=lambda: ft))
    assert "The Mar 7 rebalance plan so far" in body
    assert "Sell put" in body and "Not yet" in body and "Partly done" in body
    assert "sold 40 of 40 shares" in body
    assert "x" * 200 not in body and "…" in body  # a long plan line is clipped
    assert "A record, not a reminder" in body

    done = {"day": PLAN_DAY, "actions": [{**actions[0]}]}
    body = render_health_html(build_portfolio_health({}, follow_through=lambda: done))
    assert "Everything in the Mar 7 rebalance plan has been carried out (1 action)" in body
    assert "rebalance plan so far" not in body

    assert "rebalance plan" not in render_health_html(build_portfolio_health({}))
