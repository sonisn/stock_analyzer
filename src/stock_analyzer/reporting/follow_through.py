"""What the last rebalance plan asked for, and how much of it has happened.

The plan's actions are kept in the suggestions ledger; what was actually
done is in the brokerage's own trade records (data/activity_ledger). Set
side by side they answer a question no other part of the email does: is
the portfolio the plan describes the portfolio that exists? A plan nobody
carried out, graded later, reads as advice that didn't work.

This is a statement of fact, not a nudge. It adds no advice and no
deadline, and a plan the user decided against simply stays "not yet"
until the next rebalance replaces it.

From the trades since the plan's day:
  BUY / ADD              dollars bought. For the core fund any S&P 500 or
                         total-market fund counts (core_satellite.
                         CORE_EQUIVALENTS): buying FXAIX instead of VOO
                         builds the same core.
  TRIM / SELL            shares sold.
  SELL_PUT / WRITE_CALL  a put or call on that stock sold to open.
Measured against the size in the plan's own words — "40 shares
(~$4,000)", "~$10,000 in ..." — an action is done at 90% of it, partly
done above zero, and not yet otherwise. Reinvested dividends are not
purchases (they are REI rows, not BUY).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from typing import Any

from ..logging import get_logger

logger = get_logger(__name__)

DONE_AT = 0.9  # of the planned size; brokers round, prices move between plan and fill
BUYS = frozenset({"BUY", "ADD"})
SELLS = frozenset({"TRIM", "SELL"})
OPTIONS = {"SELL_PUT": "P", "WRITE_CALL": "C"}

_SHARES = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:\s*-\s*\d[\d,]*)?\s+shares?\b")
_DOLLARS = re.compile(r"~\$(\d[\d,]*(?:\.\d+)?)")


def planned_size(detail: str | None) -> tuple[float | None, float | None]:
    """(shares, dollars) from a plan line's sizing text, the first of each;
    a range ("120-125 shares") gives its low end."""
    text = detail or ""
    shares = _SHARES.search(text)
    dollars = _DOLLARS.search(text)
    return (
        float(shares.group(1).replace(",", "")) if shares else None,
        float(dollars.group(1).replace(",", "")) if dollars else None,
    )


def _symbol(activity: dict[str, Any]) -> str:
    sym = activity.get("symbol")
    if isinstance(sym, dict):
        sym = sym.get("symbol")
    return str(sym or "").split()[0].upper() if sym else ""


def _option(activity: dict[str, Any]) -> tuple[str, str] | None:
    """(underlying, "P" or "C") of an option trade, or None."""
    from ..data.options_symbols import OCCParseError, parse_occ

    opt = activity.get("option_symbol")
    ticker = opt.get("ticker") if isinstance(opt, dict) else opt
    if not ticker:
        return None
    try:
        parsed = parse_occ(str(ticker))
    except OCCParseError:
        return None
    return parsed.ticker.upper(), parsed.option_type


def _trades(activities: Iterable[dict[str, Any]], since: date) -> list[dict[str, Any]]:
    out = []
    for a in activities:
        day = str(a.get("trade_date") or a.get("settlement_date") or "")[:10]
        if day >= since.isoformat() and str(a.get("type") or "").upper() in ("BUY", "SELL"):
            out.append(a)
    return out


def _amount(a: dict[str, Any]) -> float:
    amount = a.get("amount")
    if amount is not None:
        return abs(float(amount))
    return abs(float(a.get("units") or 0) * float(a.get("price") or 0))


def follow_through(
    plan: list[dict[str, Any]],
    activities: Iterable[dict[str, Any]],
    *,
    since: date,
    core_names: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Each plan action ({"action", "ticker", "detail", "units_held"}) plus
    "status" ("done" | "partly" | "not yet" | "unknown") and "progress",
    a short statement of what the trades since `since` show."""
    trades = _trades(activities, since)
    core = {c.upper() for c in core_names}
    out = []
    for item in plan:
        action, ticker = str(item["action"]).upper(), str(item["ticker"]).upper()
        shares, dollars = planned_size(item.get("detail"))
        status, progress = "unknown", ""
        if action in BUYS:
            names = core if ticker in core else {ticker}
            bought = [
                a for a in trades if a["type"].upper() == "BUY" and not a.get("option_symbol")
            ]
            spent = sum(_amount(a) for a in bought if _symbol(a) in names)
            units = sum(abs(float(a.get("units") or 0)) for a in bought if _symbol(a) == ticker)
            if dollars:
                frac = spent / dollars
                progress = f"bought ${spent:,.0f} of ~${dollars:,.0f}"
            elif shares:
                frac = units / shares
                progress = f"bought {units:g} of {shares:g} shares"
            else:
                frac = 1.0 if spent > 0 else 0.0
                progress = f"bought ${spent:,.0f}"
            # A core plan line may be carried out in an equivalent fund.
            others = sorted({_symbol(a) for a in bought if _symbol(a) in names} - {ticker})
            if others:
                progress += f" (in {', '.join(others)})"
            status = _status(frac)
        elif action in SELLS:
            sold = [
                a
                for a in trades
                if a["type"].upper() == "SELL"
                and not a.get("option_symbol")
                and _symbol(a) == ticker
            ]
            units = sum(abs(float(a.get("units") or 0)) for a in sold)
            target = shares or (
                float(item["units_held"]) if action == "SELL" and item.get("units_held") else None
            )
            if target:
                frac = units / target
                progress = f"sold {units:g} of {target:g} shares"
            elif dollars:
                got = sum(_amount(a) for a in sold)
                frac = got / dollars
                progress = f"sold ${got:,.0f} of ~${dollars:,.0f}"
            else:
                frac = 1.0 if units else 0.0
                progress = f"sold {units:g} shares"
            status = _status(frac)
        elif action in OPTIONS:
            kind = OPTIONS[action]
            contracts = sum(
                abs(float(a.get("units") or 0))
                for a in trades
                if a["type"].upper() == "SELL" and _option(a) == (ticker, kind)
            )
            status = "done" if contracts else "not yet"
            progress = f"sold {contracts:g} contract(s)" if contracts else ""
        if status == "not yet":
            progress = ""  # the badge says it
        out.append({**item, "status": status, "progress": progress})
    return out


def _status(frac: float) -> str:
    if frac >= DONE_AT:
        return "done"
    return "partly" if frac > 0 else "not yet"


def latest_plan(db_path: str) -> dict[str, Any]:
    """{"day": date, "run_id", "actions": [...]} for the newest rebalance
    plan in the suggestions ledger, or {} when there is none."""
    from sqlalchemy import text

    from ..db.session import exec_sql, get_session

    with get_session(db_path) as session:
        head = exec_sql(
            session,
            text(
                "SELECT suggested_on, run_id FROM suggestions WHERE source = 'rebalance' "
                "ORDER BY suggested_on DESC, run_id IS NULL, run_id DESC LIMIT 1"
            ),
        ).first()
        if head is None:
            return {}
        day, run_id = head
        sql = (
            "SELECT action, ticker, detail, units_held FROM suggestions "
            "WHERE source = 'rebalance' AND suggested_on = :d"
        )
        params: dict[str, Any] = {"d": day}
        if run_id is not None:
            sql += " AND run_id = :r"
            params["r"] = run_id
        rows = exec_sql(session, text(sql + " ORDER BY id"), params=params).all()
    return {
        "day": date.fromisoformat(str(day)),
        "run_id": run_id,
        "actions": [
            {"action": a, "ticker": t, "detail": d or "", "units_held": u} for a, t, d, u in rows
        ],
    }


def plan_follow_through(db_path: str, *, core_fund: str) -> dict[str, Any]:
    """The latest plan with each action's status: {"day", "actions"}, or {}."""
    from ..data.activity_ledger import ledger_activities
    from ..discover.planning.core_satellite import CORE_EQUIVALENTS

    plan = latest_plan(db_path)
    if not plan or not plan["actions"]:
        return {}
    activities = [
        a for rows in ledger_activities(db_path, start=plan["day"]).values() for a in rows
    ]
    return {
        "day": plan["day"],
        "actions": follow_through(
            plan["actions"],
            activities,
            since=plan["day"],
            core_names={*CORE_EQUIVALENTS, core_fund},
        ),
    }
