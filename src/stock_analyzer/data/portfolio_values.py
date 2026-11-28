"""The portfolio's value over time: today's snapshot (holdings at the close,
open options at their mark, cash not already counted as a sweep), the
stored daily totals, and closing-price series from the bar store. Used by
the evening snapshot (cli/evening.py) and the weekly email (cli/portfolio.py)."""

from __future__ import annotations

from datetime import date, timedelta

from ..config import Settings
from ..logging import get_logger
from . import yf_gateway

logger = get_logger(__name__)


def closing_series(tickers: list[str], *, today: date) -> dict[str, list[tuple[date, float]]]:
    """{ticker: [(day, close), ...]} for ~4 months, from the bar store (one
    batched download for whatever it lacks) — enough for a holding's usual
    daily move as well as today's close."""
    closes = yf_gateway.daily_closes(tickers, today - timedelta(days=130), what="snapshot")
    return {
        t.upper(): list(zip(c["date"].to_list(), c["Close"].to_list(), strict=True))
        for t, c in closes.items()
        if c.height
    }


def snapshot_account_values(
    holdings: dict[str, list[dict]],
    cash: dict[str, float],
    *,
    prices: dict[str, float] | None = None,
    options: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """{account label: {"value", "cash"[, "options"]}} for every account in
    either feed. `cash` should already be net of a sweep held as a position
    (`reporting.health.cash_net_of_sweep`); `options` is the market value of
    open option positions, negative when written.

    Every account is listed, including the empty ones: an account worth
    nothing today still has to be known to have been there, or the day it
    is funded reads as a gain."""
    from ..reporting.health import aggregate_positions

    out: dict[str, dict[str, float]] = {}
    for label, items in holdings.items():
        value = sum(p["value"] for p in aggregate_positions({label: items}, prices).values())
        out[label] = {"value": round(value, 2), "cash": 0.0}
    for label, amount in cash.items():
        out.setdefault(label, {"value": 0.0, "cash": 0.0})["cash"] = round(float(amount), 2)
    if options is not None:
        # Written for every account, 0 included: a stored "options" key is
        # how performance tells "measured, none open" from "not measured".
        for label in out.keys() | options.keys():
            entry = out.setdefault(label, {"value": 0.0, "cash": 0.0})
            entry["options"] = round(float(options.get(label, 0.0)), 2)
    return out


def record_portfolio_snapshot(
    settings: Settings,
    holdings: dict[str, list[dict]],
    *,
    prices: dict[str, float] | None = None,
) -> None:
    """Today's total value — holdings, open options at their mark, and cash
    not already counted as a sweep holding — for the portfolio-vs-SPY
    comparison. Skipped, not guessed, when cash or options can't be read."""
    from ..db.repository import record_snapshot
    from ..db.session import get_session
    from ..reporting.health import aggregate_positions, cash_net_of_sweep
    from .brokerage import fetch_account_cash, fetch_option_values

    try:
        raw_cash = fetch_account_cash()
        if not raw_cash:
            logger.warning("No cash balance readable — portfolio snapshot skipped today")
            return
        options = fetch_option_values()
        if options is None:
            logger.warning("Option positions unreadable — portfolio snapshot skipped today")
            return
        cash = cash_net_of_sweep(holdings, raw_cash)
        value = sum(p["value"] for p in aggregate_positions(holdings, prices).values())
        with get_session(settings.discover_db_path) as session:
            record_snapshot(
                session,
                day=date.today().isoformat(),
                holdings_value=value + sum(options.values()),
                cash=sum(cash.values()),
                accounts=snapshot_account_values(holdings, cash, prices=prices, options=options),
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not record today's portfolio snapshot (%s)", e)


def stored_totals(settings: Settings) -> list[tuple[date, float]]:
    """[(day, total)] from portfolio_snapshots, oldest first."""
    from ..db.repository import fetch_snapshots
    from ..db.session import get_session

    with get_session(settings.discover_db_path) as session:
        return [
            (date.fromisoformat(str(s.day)[:10]), float(s.total)) for s in fetch_snapshots(session)
        ]
