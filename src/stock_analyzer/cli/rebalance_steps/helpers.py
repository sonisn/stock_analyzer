"""History, position and subject helpers shared by the rebalance steps."""

from __future__ import annotations

from datetime import date
from typing import Any

from ...db.repository import fetch_recent_holdings_history
from ...db.session import get_session
from ...discover.reports.report import build_rebalance_sections
from ...logging import get_logger

logger = get_logger("stock_analyzer.cli.rebalance")

__all__ = ["build_rebalance_sections"]  # re-exported for cli/rebalance


def build_history_block(db_path: str, *, n_runs: int = 3) -> str:
    """Reach into the discover DB and produce a compact `Previous decisions`
    block for the rebalancer prompt. Per-holding format:

        AAPL: HOLD-8 (2026-05-05) -> HOLD-7 (2026-05-10) -> today

    Oldest first so the LLM sees chronological drift left-to-right. Returns
    an empty string if no history exists (first run, fresh DB, or every
    prior run was a discover-only run).
    """
    try:
        with get_session(db_path) as session:
            history = fetch_recent_holdings_history(session, n_runs=n_runs)
    except Exception as e:
        logger.warning("history fetch failed (%s) — proceeding without it", e)
        return ""
    if not history:
        return ""
    lines: list[str] = []
    for ticker in sorted(history.keys()):
        entries = history[ticker]
        parts: list[str] = []
        for e in entries:
            verdict = e.get("verdict") or "?"
            conf = e.get("confidence")
            run_at = (e.get("run_at") or "")[:10]
            label = f"{verdict}-{conf}" if conf is not None else verdict
            parts.append(f"{label} ({run_at})")
        parts.append("today")
        lines.append(f"{ticker}: {' -> '.join(parts)}")
    return "\n".join(lines)


def aggregate_positions(
    holdings: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    """Collapse holdings-across-accounts into one position per ticker."""
    agg: dict[str, dict[str, float]] = {}
    for items in holdings.values():
        for h in items:
            ticker = h.get("ticker")
            units = h.get("units") or 0
            avg = h.get("average_purchase_price") or 0
            if not ticker or not units:
                continue
            cur = agg.setdefault(ticker, {"units": 0.0, "cost": 0.0, "value": 0.0})
            cur["units"] += float(units)
            cur["cost"] += float(units) * float(avg)
            cur["value"] += float(units) * float(h.get("price") or 0)
    out: dict[str, dict[str, float]] = {}
    for ticker, v in agg.items():
        if v["units"]:
            out[ticker] = {
                "units": v["units"],
                "avg_buy_price": v["cost"] / v["units"],
                "cost_basis": v["cost"],
                # At the broker's price: what the core-fund share is measured on.
                "value": v["value"],
            }
    return out


def build_email_subject(
    *, action_count: int, gross_premium_usd: float, plan_failed: bool = False
) -> str:
    """Subject line for the rebalance email. Annotates premium total
    only when WRITE_CALL / SELL_PUT actions produced a non-trivial credit.

    A run whose plan was lost says so in the subject: the body of a failed
    run and the body of a genuine "hold everything" run look the same from
    the inbox, and only one of them is safe to skim past."""
    today = date.today()
    base = f"Portfolio Rebalance — {today.strftime('%b-%d')}"
    if plan_failed:
        return f"{base} — PLAN INCOMPLETE, re-run needed"
    if gross_premium_usd >= 1.0:
        return f"{base} ({action_count} actions + ${gross_premium_usd:,.0f} premium)"
    return base
