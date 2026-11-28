"""The "Portfolio health" block — the deterministic top of the daily email.

No LLM calls. It reuses the checks the discover/rebalance pipelines run,
applied to today's holdings, so the daily email flags what needs attention
between rebalance runs:

  - snapshot: market value and unrealized P/L;
  - drawdown review: positions down 20%+ from cost. Holdings are long-term
    (3-5 year) investments, so this asks for a thesis re-check, not a sale
    (same threshold as discover/rebalance_holdings.flag_drawdown_reviews);
  - thesis check: holdings that were recent discover picks, re-checked
    against their own targets and trend (discover/tracking/thesis_tracker.py);
  - sector weight: any sector above the Sizer's book cap
    (DISCOVER_MAX_SECTOR_PCT);
  - tax-loss harvesting: taxable slices past the HARVEST_* thresholds
    (discover/tax/tax_harvest.py; swaps are in the rebalance report, which has
    the peer data);
  - earnings in the next 7 days, and results of the last 7 days: the
    estimate direction since the report says whether the long-term case
    changed (discover/tracking/post_earnings.py);
  - dividend income: forward annual income and yield, and what the last
    12 months paid — reinvested automatically or left as cash
    (discover/planning/income.py);
  - add on weakness: holdings 15%+ below their 52-week high with the
    long-term case intact — candidates for new money (discover/planning/add_on.py);
  - reinvestment ideas: whenever a line suggests selling, it names where
    the money could go — a recent discover pick not held, outside any
    over-cap sector (discover/planning/reinvest.py), or for a tax-loss sale a
    same-sector swap that keeps the exposure;
  - earnings standouts: companies anywhere in the US market that beat,
    were rewarded and then revised up, confirmed by the nightly
    `earnings-watch` (discover/earnings_standouts.py), each with a chart
    and a long-term view;
  - insider buying: companies where 2+ insiders bought on the open market
    in the last 90 days, shown when the cluster forms (data/insider_buying.py);
  - pick scorecard: the discover picks graded six months on, one cohort
    per month picked, against SPY over the same days
    (discover/tracking/pick_scorecard.py).

Each check is isolated: one that fails is listed as unavailable and the
rest still render.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..logging import get_logger
from .target_bar import analyst_target_html, target_summary

logger = get_logger(__name__)

# SPY's long-run yearly return is about 10%; a goal that needs more than
# that from here is shown in red.
GOAL_PACE_WARN = 0.10

DRAWDOWN_REVIEW_PCT = -20.0  # discover/rebalance_holdings.flag_drawdown_reviews
EARNINGS_DAYS = 7
MAX_ANALYST_LINES = 6  # per standout, newest first


@dataclass
class PortfolioHealth:
    snapshot: dict[str, float] = field(default_factory=dict)
    drawdowns: list[dict[str, Any]] = field(default_factory=list)
    thesis: list[dict[str, Any]] = field(default_factory=list)
    sectors: list[dict[str, Any]] = field(default_factory=list)
    harvest: list[dict[str, Any]] = field(default_factory=list)
    earnings: list[dict[str, Any]] = field(default_factory=list)
    reinvest: list[dict[str, Any]] = field(default_factory=list)
    income: dict[str, Any] = field(default_factory=dict)
    earnings_results: list[dict[str, Any]] = field(default_factory=list)
    add_on: list[dict[str, Any]] = field(default_factory=list)
    pick_scorecard: dict[str, Any] = field(default_factory=dict)
    # Confirmed earnings standouts; the daily job hangs "details" (market
    # data, "chart_cid", "view") on each it can.
    standouts: list[dict[str, Any]] = field(default_factory=list)
    # New insider-buying clusters (data/insider_buying.clusters rows).
    insider_clusters: list[dict[str, Any]] = field(default_factory=list)
    # Tracked hedge funds' 13F moves in holdings: {ticker: [move, ...]}.
    fund_moves: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    sector_by_ticker: dict[str, str] = field(default_factory=dict)
    values: dict[str, float] = field(default_factory=dict)  # ticker -> market value
    units: dict[str, float] = field(default_factory=dict)  # ticker -> shares held
    max_sector_pct: float = 30.0
    unavailable: list[str] = field(default_factory=list)
    # Data-quality notes (a stale account price, a missing cost basis):
    # things that make the numbers above worth a second look.
    data_notes: list[str] = field(default_factory=list)
    # Short calls already written against these holdings
    # (data/brokerage.fetch_covered_call_obligations). Shares backing a
    # call are promised: selling them turns the call naked, so no sale
    # suggestion here is free.
    covered_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    # {ticker: a costed roll that keeps the shares} — see discover/cc_roll.
    roll_ideas: dict[str, str] = field(default_factory=dict)
    # Six-month sector returns with leaders and laggards
    # (data/sector_rotation). The report showed which sectors the
    # PORTFOLIO is heavy in and never which ones the MARKET is rewarding,
    # so a pick outside the leadership looked like an oversight.
    sector_rotation: dict[str, Any] = field(default_factory=dict)
    # {ticker: market data for a stock the report suggests buying}. A
    # holding gets a chart, trends and a valuation; an idea got a ticker
    # and a sentence, which is not enough to act on.
    idea_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    # {ticker: contracted-but-undelivered revenue} (data/backlog.py).
    # Price and book can say opposite things: AVGO was called BROKEN on
    # 2026-09-20 with its book up 552% over the year.
    backlog: dict[str, dict[str, Any]] = field(default_factory=dict)
    # {ticker: {account: units}} — a call can only be written against
    # shares sitting in one account, so coverage is an per-account fact.
    units_by_account: dict[str, dict[str, float]] = field(default_factory=dict)
    # Accounts approved to trade options (OPTIONS_ACCOUNTS; empty = all).
    # The Schwab HSA holds 73 uncovered BE shares and cannot write a call
    # against them until an options application is filed, which is a
    # different situation from having no shares spare.
    options_accounts: tuple[str, ...] = ()
    # Overnight and trailing moves on the exchanges that price this
    # portfolio's demand (data/world_markets.py). Context, never a
    # decision: these are 3-5 year holdings.
    world_markets: list[dict[str, Any]] = field(default_factory=list)
    # Steady yearly return still needed for GOAL_TARGET_USD (discover/goal_pace).
    goal_pace: dict[str, Any] = field(default_factory=dict)
    # Holdings whose IBD-style ratings turned (reporting/leaders.holding_checks).
    market_checks: list[dict[str, Any]] = field(default_factory=list)
    # Direction of the sectors you hold (reporting/leaders.held_sector_trends).
    sector_trends: list[dict[str, Any]] = field(default_factory=list)
    # Correlated groups and volatility caps (discover/concentration.as_dict).
    concentration: dict[str, Any] = field(default_factory=dict)
    # The whole portfolio's fall from its 1-year high, with SPY over the
    # same days (cli/portfolio.portfolio_drawdown_for).
    portfolio_drawdown: dict[str, Any] = field(default_factory=dict)
    # The latest IBD-style market status (ibd_market): context, not a signal.
    market: dict[str, Any] = field(default_factory=dict)
    # Accounts the broker has stopped syncing. Not a footnote like the
    # notes above — until the connection is restored every number for
    # that account describes the day it went dark, so it leads the email.
    stale_accounts: list[str] = field(default_factory=list)


# Money-market funds hold a $1.00 net asset value by design, so a cash
# sweep reads as tens of thousands of "shares". SPAXX offered 208 covered
# call contracts before this: the quote type would have caught it, but
# only when a caller happened to pass one, and the quarterly review does
# not. A price pinned to a dollar is the fact itself.
_CASH_LIKE_SYMBOLS = frozenset(
    {"SPAXX", "FDRXX", "SPRXX", "FZFXX", "VMFXX", "VMRXX", "SWVXX", "SNVXX", "SNSXX"}
)
_CASH_NAV_TOLERANCE = 0.02


def is_cash_like(ticker: str, price: float | None) -> bool:
    """A cash sweep or money-market fund rather than a tradable equity."""
    if str(ticker or "").upper() in _CASH_LIKE_SYMBOLS:
        return True
    try:
        value = float(price) if price is not None else None
    except TypeError, ValueError:
        return False
    return value is not None and abs(value - 1.0) <= _CASH_NAV_TOLERANCE


def cash_net_of_sweep(
    holdings: dict[str, list[dict[str, Any]]],
    cash: dict[str, float],
) -> dict[str, float]:
    """Each account's cash, less a sweep fund the broker ALSO lists as a
    position.

    Fidelity reports its core money-market position (SPAXX) both as a
    holding and as the account's cash balance, so holdings + cash counted
    it twice — $20,846 on 2026-09-25, 4% of the portfolio. When the cash
    balance covers the cash-like positions, they are the same dollars and
    the cash side is reduced; a broker whose cash is a separate, smaller
    balance is left alone.
    """
    out: dict[str, float] = {}
    for account, amount in cash.items():
        sweep = sum(
            float(h.get("units") or 0) * float(h.get("price") or 0)
            for h in holdings.get(account, [])
            if is_cash_like(str(h.get("ticker") or ""), h.get("price"))
        )
        amount = float(amount)
        out[account] = round(amount - sweep, 2) if sweep > 0 and amount >= sweep - 1.0 else amount
    return out


def aggregate_positions(
    holdings: dict[str, list[dict[str, Any]]],
    prices: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """{ticker: units, cost, value} across accounts, from brokerage rows.

    `prices` (data/pricing.py) values every account's slice of a ticker at
    the same price; without it each account's own — possibly stale — price
    is used, which is how one holding ended up worth two different amounts
    in the same email.
    """
    prices = prices or {}
    out: dict[str, dict[str, float]] = {}
    for items in holdings.values():
        for h in items:
            ticker = h.get("ticker")
            units = float(h.get("units") or 0)
            if not ticker or not units:
                continue
            price = prices.get(str(ticker).upper()) or float(h.get("price") or 0)
            row = out.setdefault(ticker, {"units": 0.0, "cost": 0.0, "value": 0.0})
            row["units"] += units
            row["cost"] += units * float(h.get("average_purchase_price") or 0)
            row["value"] += units * price
    return out


def build_portfolio_health(
    holdings: dict[str, list[dict[str, Any]]],
    *,
    prices: dict[str, float] | None = None,
    data_notes: list[str] | None = None,
    stale_accounts: list[str] | None = None,
    covered_calls: dict[str, dict[str, Any]] | None = None,
    roll_ideas: dict[str, str] | None = None,
    sector_rotation: dict[str, Any] | None = None,
    backlog: dict[str, dict[str, Any]] | None = None,
    optionable: set[str] | None = None,
    options_accounts: tuple[str, ...] = (),
    world_markets: list[dict[str, Any]] | None = None,
    max_sector_pct: float = 30.0,
    sector_of: Callable[[list[str]], dict[str, str]] | None = None,
    held_thesis_checks: Callable[[set[str]], list[dict[str, Any]]] | None = None,
    harvest: Callable[[], list[dict[str, Any]]] | None = None,
    earnings: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    reinvest: Callable[[set[str], set[str], int], list[dict[str, Any]]] | None = None,
    income: Callable[[dict[str, float], dict[str, float]], dict[str, Any]] | None = None,
    add_on: Callable[..., list[dict[str, Any]]] | None = None,
    earnings_results: Callable[[], list[dict[str, Any]]] | None = None,
    pick_scorecard: Callable[[], dict[str, Any]] | None = None,
    standouts: Callable[[], list[dict[str, Any]]] | None = None,
    insider_clusters: Callable[[], list[dict[str, Any]]] | None = None,
    fund_moves: Callable[[list[str]], dict[str, list[dict[str, Any]]]] | None = None,
) -> PortfolioHealth:
    """`reinvest(held, over_cap_sectors, n)` returns up to `n` ranked ideas
    for sale proceeds; it is only called when something suggests a sale."""
    health = PortfolioHealth(max_sector_pct=max_sector_pct)
    health.data_notes.extend(data_notes or [])
    health.stale_accounts.extend(stale_accounts or [])
    health.world_markets.extend(world_markets or [])
    health.covered_calls.update(covered_calls or {})
    health.options_accounts = tuple(options_accounts or ())
    health.roll_ideas.update(roll_ideas or {})
    health.sector_rotation.update(sector_rotation or {})
    health.backlog.update(backlog or {})
    _count_writable_units(health, holdings, optionable)
    positions = aggregate_positions(holdings, prices)
    tickers = sorted(positions)

    def attempt(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — one check must not sink the email
            logger.warning("Portfolio health: %s check failed: %s", name, e)
            health.unavailable.append(name)

    def thesis() -> None:
        if held_thesis_checks is not None:
            health.thesis = [c for c in held_thesis_checks(set(tickers)) if c["status"] != "INTACT"]

    def harvesting() -> None:
        if harvest is not None:
            health.harvest = harvest()

    def upcoming() -> None:
        if earnings is not None:
            health.earnings = sorted(earnings(tickers).values(), key=lambda e: e["days_until"])

    attempt("snapshot", lambda: _snapshot(health, positions))
    attempt("drawdown review", lambda: _drawdowns(health, positions))
    if sector_of is not None:
        attempt("sector weights", lambda: _sector_weights(health, positions, sector_of))
    attempt("thesis check", thesis)
    attempt("tax-loss harvesting", harvesting)
    attempt("earnings calendar", upcoming)

    def dividends() -> None:
        if income is not None:
            health.income = income(health.units, health.values)

    def dips() -> None:
        if add_on is not None:
            health.add_on = add_on(
                values=health.values,
                sector_of=health.sector_by_ticker,
                over_cap_sectors={r["sector"] for r in health.sectors if r["over"]},
                # Anything already flagged for a thesis re-check or a loss
                # sale isn't also offered as a place for new money.
                thesis_flagged={c["ticker"] for c in health.thesis}
                | {r["ticker"] for r in health.drawdowns}
                | {c["ticker"] for c in health.harvest},
            )

    def results() -> None:
        if earnings_results is not None:
            health.earnings_results = earnings_results()

    attempt("earnings results", results)
    attempt("dividend income", dividends)
    attempt("add on weakness", dips)

    def ideas() -> None:
        sales = len(_sale_items(health)) + (1 if health.income.get("cash_12m") else 0)
        if reinvest is not None and sales:
            over = {r["sector"] for r in health.sectors if r["over"]}
            health.reinvest = reinvest(set(tickers), over, min(sales, 3))

    attempt("reinvestment ideas", ideas)

    def scorecard() -> None:
        if pick_scorecard is not None:
            health.pick_scorecard = pick_scorecard()

    attempt("pick scorecard", scorecard)

    def beats() -> None:
        if standouts is not None:
            health.standouts = standouts()

    attempt("earnings standouts", beats)

    def insiders() -> None:
        if insider_clusters is not None:
            health.insider_clusters = insider_clusters()

    attempt("insider buying", insiders)

    def funds() -> None:
        if fund_moves is not None:
            health.fund_moves = fund_moves(tickers)

    attempt("hedge-fund 13F", funds)
    return health


def _count_writable_units(
    health: PortfolioHealth,
    holdings: dict[str, list[dict[str, Any]]],
    optionable: set[str] | None,
) -> None:
    """Shares per ticker per account that a call could be written against.

    Without this filter SPAXX showed 208 writable contracts, a 401(k)
    commingled pool showed 40 shares of headroom, and Taronis Technologies
    — whose registration the SEC revoked in 2023 — offered a contract.
    """
    from ..data.brokerage import is_listed_symbol

    for account, items in (holdings or {}).items():
        for item in items:
            ticker = str(item.get("ticker") or "")
            units = float(item.get("units") or 0)
            if not ticker or units <= 0:
                continue
            if not is_listed_symbol(ticker, item.get("kind")):
                continue
            if is_cash_like(ticker, item.get("price")):
                continue
            if optionable is not None and ticker.upper() not in optionable:
                continue
            per_ticker = health.units_by_account.setdefault(ticker, {})
            per_ticker[account] = per_ticker.get(account, 0.0) + units


def _snapshot(health: PortfolioHealth, positions: dict[str, dict[str, float]]) -> None:
    value = sum(p["value"] for p in positions.values())
    # Unrealized is measured only over positions that have BOTH a value
    # and a cost basis. Summing all the value against only the known
    # cost counted a position with no cost basis as pure profit.
    priced = [p for p in positions.values() if p["value"] and p["cost"]]
    cost = sum(p["cost"] for p in priced)
    matched = sum(p["value"] for p in priced)
    no_basis = [t for t, p in positions.items() if p["value"] and not p["cost"]]
    if no_basis:
        health.data_notes.append(
            "no cost basis for " + ", ".join(sorted(no_basis)) + " — left out of unrealized P/L"
        )
    health.values = {t: p["value"] for t, p in positions.items()}
    health.units = {t: p["units"] for t, p in positions.items()}
    health.snapshot = {
        "positions": len(positions),
        "value": value,
        "unrealized": matched - cost,
        "unrealized_pct": (matched / cost - 1) * 100 if cost else 0.0,
    }


def _drawdowns(health: PortfolioHealth, positions: dict[str, dict[str, float]]) -> None:
    for t in sorted(positions):
        p = positions[t]
        if not p["cost"] or not p["value"]:
            continue
        pnl = (p["value"] / p["cost"] - 1) * 100
        if pnl <= DRAWDOWN_REVIEW_PCT:
            health.drawdowns.append({"ticker": t, "pnl_pct": pnl, "value": p["value"]})
    health.drawdowns.sort(key=lambda r: r["pnl_pct"])


def _sector_weights(
    health: PortfolioHealth,
    positions: dict[str, dict[str, float]],
    sector_of: Callable[[list[str]], dict[str, str]],
) -> None:
    by_ticker = sector_of(sorted(positions))
    health.sector_by_ticker = dict(by_ticker)
    total = sum(p["value"] for p in positions.values())
    weights: dict[str, float] = {}
    for t, p in positions.items():
        weights[by_ticker.get(t) or "Unknown"] = (
            weights.get(by_ticker.get(t) or "Unknown", 0.0) + p["value"]
        )
    for sector, value in sorted(weights.items(), key=lambda kv: -kv[1]):
        pct = value / total * 100 if total else 0.0
        health.sectors.append(
            {
                "sector": sector,
                "pct": pct,
                "over": sector != "Unknown" and pct > health.max_sector_pct,
            }
        )


def _sale_items(h: PortfolioHealth) -> list[str]:
    """Tickers the email suggests selling (or may, after a thesis
    re-check) — each gets a destination for the money."""
    out = [c["ticker"] for c in h.thesis if c["status"] == "BROKEN"]
    out += [r["ticker"] for r in h.drawdowns if r["ticker"] not in out]
    out += [c["ticker"] for c in h.harvest if not c.get("swap_candidates")]
    return out


# --- rendering -------------------------------------------------------------------

_BADGE = {
    "BROKEN": ("#9c1010", "#fde4e4"),
    "TARGET HIT": ("#0e6432", "#e6f4ea"),
    "WATCH": ("#8a4a00", "#fff4e0"),
    "DRAWDOWN": ("#8a4a00", "#fff4e0"),
    "OVER CAP": ("#8a4a00", "#fff4e0"),
    "GOOD CALL": ("#0e6432", "#e6f4ea"),
    "MISSED": ("#9c1010", "#fde4e4"),
    "ADD ON DIP": ("#0e6432", "#e6f4ea"),
    "EARNINGS CUT": ("#9c1010", "#fde4e4"),
    "ON TRACK": ("#0e6432", "#e6f4ea"),
    "AT RISK": ("#8a4a00", "#fff4e0"),
    "OFF TRACK": ("#9c1010", "#fde4e4"),
    "TAX": ("#8a4a00", "#fff4e0"),
    "CONCENTRATED": ("#9c1010", "#fde4e4"),
    "TOO VOLATILE": ("#8a4a00", "#fff4e0"),
}


def _badge(label: str) -> str:
    fg, bg = _BADGE.get(label, ("#374151", "#f3f4f6"))
    return (
        f'<span style="display:inline-block;padding:1px 8px;border-radius:999px;'
        f'font-size:11px;font-weight:600;color:{fg};background:{bg}">{html.escape(label)}</span>'
    )


def _table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f'<th style="width:auto">{html.escape(h)}</th>' for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="health"><tr>{head}</tr>{body}</table>'


def _money(v: float) -> str:
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def render_health_html(h: PortfolioHealth) -> str:
    alerts = [
        _drawdowns_html(h),
        _thesis_html(h),
        _market_checks_html(h),
        _over_cap_html(h),
        _concentration_html(h),
        _harvest_html(h),
    ]
    parts = [
        '<section class="health"><h2>Portfolio health</h2>',
        _snapshot_html(h),
        _risk_strip_html(h),
        _goal_pace_html(h),
        _sector_trends_html(h),
        *alerts,
        _add_on_html(h),
        _income_html(h),
        _reinvest_html(h),
        _earnings_results_html(h),
        _upcoming_earnings_html(h),
        render_standouts_html(h),
        render_insider_clusters_html(h),
        render_fund_moves_html(h),
        _pick_scorecard_html(h),
    ]
    if not any(alerts):
        parts.append("<p>No drawdown, thesis, sector or tax-loss alerts today.</p>")
    top = [r for r in h.sectors if r["sector"] != "Unknown"][:3]
    if top:
        parts.append(
            '<p style="font-size:13px;color:#6b7280">Largest sectors: '
            + ", ".join(f"{html.escape(r['sector'])} {r['pct']:.0f}%" for r in top)
            + "</p>"
        )
    parts.append(render_backlog_html(h))
    parts.append(render_idea_details_html(h))
    parts.append(render_sector_rotation_html(h))
    parts.append(render_covered_calls_html(h))
    parts.append(render_world_markets_html(h))
    if h.stale_accounts:
        parts.append(
            '<p style="font-size:13px;color:#9c1010"><b>Stale account data:</b> '
            + html.escape("; ".join(h.stale_accounts))
            + "</p>"
        )
    if h.data_notes:
        parts.append(
            '<p style="font-size:13px;color:#9c1010">Check the data: '
            + html.escape("; ".join(h.data_notes))
            + "</p>"
        )
    if h.unavailable:
        parts.append(
            '<p style="font-size:13px;color:#6b7280">Unavailable today: '
            + html.escape(", ".join(h.unavailable))
            + "</p>"
        )
    parts.append("</section>")
    return "".join(parts)


def _risk_strip_html(h: PortfolioHealth) -> str:
    """One line: how far the portfolio is below its high next to SPY, and
    the market status — read as context, not as a reason to trade."""
    parts = []
    d = h.portfolio_drawdown
    if d and d.get("pct", 0) >= 1:
        spy = (
            f" (SPY {d['spy_pct']:+.1f}% over the same days)"
            if d.get("spy_pct") is not None
            else ""
        )
        parts.append(
            f"<b>{d['pct']:.1f}% below</b> the {_money(d['peak'])} high of "
            f"{html.escape(str(d['peak_day']))}{spy}"
        )
    m = h.market
    if m and m.get("status"):
        parts.append(
            f"market: <b>{html.escape(m['status'])}</b>"
            + (f" ({html.escape(m['detail'])})" if m.get("detail") else "")
            + (
                " — historically a poor time to sell and an average-or-better time to keep "
                "buying in steps"
                if m["status"] == "Market in correction"
                else ""
            )
        )
    if not parts:
        return ""
    return '<p style="font-size:13px">' + " · ".join(parts) + ".</p>"


def _concentration_html(h: PortfolioHealth) -> str:
    """Groups of holdings that move together, and stocks too big for how
    much they swing."""
    c = h.concentration
    groups = [g for g in c.get("groups") or [] if g.get("over")]
    vols = [v for v in c.get("vol_caps") or [] if v.get("over")]
    if not groups and not vols:
        return ""
    rows = []
    for g in groups:
        worst = g.get("worst_drop_pct")
        rows.append(
            [
                _badge("CONCENTRATED"),
                html.escape(", ".join(g["tickers"])),
                f"{g['pct']:.0f}% (cap {c['max_group_pct']:g}%)",
                (f"-{worst:.0f}% / {_money(-g['loss_at_worst_usd'])}" if worst else "—"),
                _money(g["trim_usd"]),
            ]
        )
    for v in vols:
        rows.append(
            [
                _badge("TOO VOLATILE"),
                f"{html.escape(v['ticker'])} (swings {v['vol_pct']:.0f}%/yr)",
                f"{v['pct']:.0f}% (cap {v['cap_pct']:g}%)",
                "—",
                _money(v["trim_usd"]),
            ]
        )
    return (
        "<h3>Concentration: how much rides on one bet</h3>"
        + _table(
            [
                "",
                "Holdings",
                "Share of portfolio",
                "Past-year worst fall, at today's size",
                "Over by",
            ],
            rows,
        )
        + '<p style="font-size:13px;color:#6b7280">Position sizing, not a view on the companies. '
        + (
            "Trim toward the cap a step at a time, in the IRA/401(k)/HSA first (no tax); the "
            "rebalance does this and blocks new buys into the group.</p>"
            if c.get("group_trims")
            else "No sale for concentration alone: the rebalance blocks new buys into the "
            "group and puts new money elsewhere. A stock over its volatility cap is still "
            "trimmed.</p>"
        )
    )


def _goal_pace_html(h: PortfolioHealth) -> str:
    """One line: the steady return still needed to reach the goal, and
    how that moved since tracking began (rising = falling behind)."""
    p = h.goal_pace
    if not p:
        return ""
    goal = f"${p['target'] / 1e6:,.1f}M by {p['goal_date']:%b %Y}"
    if p["needed"] is None:
        text = f"Goal {goal}: out of reach at any steady return with ${p['monthly']:,.0f} a month."
        return f'<p style="font-size:13px;color:#9c1010">{html.escape(text)}</p>'
    text = (
        f"Goal {goal}: needs {p['needed']:.1%} a year from here, "
        f"with ${p['monthly']:,.0f} a month going in"
    )
    if p.get("was") is not None:
        moved = (p["needed"] - p["was"]) * 100
        if abs(moved) < 0.05:
            trend = "unchanged"
        else:
            trend = f"{'behind' if moved > 0 else 'ahead'}: {moved:+.1f} pts"
        text += f" (was {p['was']:.1%} on {p['since']:%b %d}, {trend})"
    color = "#9c1010" if p["needed"] > GOAL_PACE_WARN else "#374151"
    return f'<p style="font-size:13px;color:{color}">{html.escape(text)}.</p>'


def _snapshot_html(h: PortfolioHealth) -> str:
    s = h.snapshot
    if not s:
        return ""
    color = "#0e6432" if s["unrealized"] >= 0 else "#9c1010"
    return (
        '<p class="health-strip">'
        f"<b>{_money(s['value'])}</b> across {int(s['positions'])} positions · unrealized "
        f'<b style="color:{color}">{_money(s["unrealized"])} ({s["unrealized_pct"]:+.1f}%)</b></p>'
    )


def _drawdowns_html(h: PortfolioHealth) -> str:
    if not h.drawdowns:
        return ""
    return "<h3>Down 20%+ from cost: re-check the long-term thesis</h3>" + _table(
        ["", "Ticker", "From cost"],
        [
            [_badge("DRAWDOWN"), html.escape(r["ticker"]), f"{r['pnl_pct']:+.1f}%"]
            for r in h.drawdowns
        ],
    )


_TREND_COLOR = {
    "Leading": "#0e6432",
    "Uptrend": "#0e6432",
    "Caution": "#8a5a00",
    "Correction": "#9c1010",
}
_TREND_ICON = {"Leading": "▲", "Uptrend": "▲", "Caution": "◆", "Correction": "▼"}


def _sector_trends_html(h: PortfolioHealth) -> str:
    """One line: the direction of each sector you hold, worst first."""
    if not h.sector_trends:
        return ""
    parts = []
    for t in h.sector_trends:
        color = _TREND_COLOR.get(t["status"], "#374151")
        why = (
            f": {t['reasons']}" if t["status"] in ("Caution", "Correction") and t["reasons"] else ""
        )
        rank = f" (#{t['rank']})" if t.get("rank") else ""
        parts.append(
            f'<span style="color:{color};font-weight:600">{_TREND_ICON.get(t["status"], "")} '
            f"{html.escape(t['sector'])} {html.escape(t['status'])}{rank}</span>"
            f'{html.escape(why)} <span style="color:#6b7280">({t["pct"]:.0f}% of holdings)</span>'
        )
    return '<p style="font-size:13px">Your sectors: ' + " · ".join(parts) + "</p>"


def _market_checks_html(h: PortfolioHealth) -> str:
    """Holdings the market has turned on. A prompt to re-read the thesis:
    for a 3-5 year holding, price action alone is not a reason to sell."""
    if not h.market_checks:
        return ""
    rows = []
    for c in h.market_checks:
        alt = c.get("alternative")
        rows.append(
            [
                _badge("RE-CHECK"),
                html.escape(c["ticker"]),
                html.escape("; ".join(c["reasons"])),
                html.escape(f"{alt['ticker']} (Composite {alt['composite']}, {alt['industry']})")
                if alt
                else "—",
            ]
        )
    return "<h3>Market turned on these: re-check the thesis (not a sell signal)</h3>" + _table(
        ["", "Ticker", "What changed", "Strongest in its group you don’t own"], rows
    )


def _thesis_html(h: PortfolioHealth) -> str:
    if not h.thesis:
        return ""
    return "<h3>Held former picks: thesis check</h3>" + _table(
        ["", "Ticker", "Since pick", "vs SPY", "Why"],
        [
            [
                _badge(c["status"]),
                html.escape(c["ticker"]),
                f"{c['return_pct']:+.1f}%",
                f"{c['excess_pct']:+.1f} pts" if c.get("excess_pct") is not None else "—",
                html.escape("; ".join(x["text"] for x in c["signals"] if x["severity"] != "info")),
            ]
            for c in h.thesis
        ],
    )


def _over_cap_html(h: PortfolioHealth) -> str:
    over = [r for r in h.sectors if r["over"]]
    if not over:
        return ""
    return "<h3>Sector weight above the cap</h3>" + _table(
        ["", "Sector", "Share of holdings"],
        [[_badge("OVER CAP"), html.escape(r["sector"]), f"{r['pct']:.1f}%"] for r in over],
    )


def _harvest_html(h: PortfolioHealth) -> str:
    if not h.harvest:
        return ""
    return "<h3>Tax-loss harvesting candidates</h3>" + _table(
        ["Ticker", "Account", "Loss", "Est. tax saving", "Note"],
        [
            [
                html.escape(c["ticker"]),
                html.escape(c["account"]),
                f"{_money(c['loss_usd'])} ({c['loss_pct']:+.1f}%)",
                f"~{_money(c['est_tax_saving_usd'])}",
                html.escape(
                    f"bought within 30 days — a loss sale before {c['wash_sale_until']} "
                    "may be a wash sale"
                    if c.get("wash_sale_until")
                    else f"no rebuy until {c['rebuy_ok_after']}"
                ),
            ]
            for c in h.harvest
        ],
    )


def _add_on_html(h: PortfolioHealth) -> str:
    if not h.add_on:
        return ""
    return "<h3>Add on weakness (long-term case intact)</h3>" + _table(
        ["Ticker", "Below 52-week high", "Share of portfolio", "Sector"],
        [
            [
                html.escape(a["ticker"]),
                f"{a['off_high_pct']:+.1f}%",
                f"{a['weight_pct']:.1f}%",
                html.escape(a.get("sector") or "—"),
            ]
            for a in h.add_on
        ],
    )


def _pick_scorecard_html(h: PortfolioHealth) -> str:
    sc = h.pick_scorecard
    if not sc:
        return ""
    parts = [
        _scorecard_block(sc, "Discover picks", "Picked", "pick"),
        _vs_screen_html(sc.get("vs_screen") or []),
        _calibration_html(sc.get("calibration") or {}),
        _calibration_html(
            sc.get("analyst") or {},
            title="Does the Analyst's score mean anything?",
            what="Analyst scores",
        ),
        _scorecard_block(sc.get("standouts") or {}, "Earnings standouts", "Shown", "standout"),
        _scorecard_block(sc.get("insider") or {}, "Insider-buying clusters", "Shown", "cluster"),
    ]
    if not any(parts):
        return ""
    return "<h3>Scorecard: six months after each idea</h3>" + "".join(parts)


def _vs_screen_html(rows: list[dict[str, Any]]) -> str:
    """Picks against the screen's own top names and its whole pool."""
    if not rows:
        return ""
    from ..discover.tracking.pick_scorecard import SCREEN_TOP

    def cell(c: dict[str, Any] | None) -> str:
        if c is None:
            return "—"
        return f"{c['excess_pct']:+.1f}% <small>({c['beat_spy']:.0%} of {c['picks']})</small>"

    return (
        "<h4>Picks vs the screen they came from</h4>"
        + _table(
            [
                "Picked",
                "Picks vs SPY",
                f"Screen top {SCREEN_TOP}",
                f"Evidence top {SCREEN_TOP}",
                "Everything that passed",
            ],
            [
                [
                    html.escape(r["cohort"]),
                    f"<b>{cell(r['picks'])}</b>",
                    cell(r["top"]),
                    cell(r.get("evidence")),
                    cell(r["pool"]),
                ]
                for r in rows
            ],
        )
        + '<p style="font-size:13px;color:#6b7280">Average return over SPY, and how many beat '
        f"it. The evidence top {SCREEN_TOP} ranks only on signals that held up when tested "
        "(contracted backlog growth, gross profitability, insider-buying clusters) and the "
        "model never sees it. If the picks keep trailing either, the model step is not "
        "adding to what measured evidence already chose.</p>"
    )


def _calibration_html(
    cal: dict[str, Any],
    *,
    title: str = "Does conviction mean anything?",
    what: str = "Conviction",
) -> str:
    """Graded names by a model's own rating: the picks by conviction and
    provider agreement, or every analysed name by the Analyst's score."""
    from ..discover.tracking.pick_scorecard import CALIBRATION_MIN_PICKS

    graded = cal.get("graded") or 0
    if not graded:
        return ""
    if graded < CALIBRATION_MIN_PICKS:
        return (
            f'<p style="font-size:13px;color:#6b7280">{html.escape(what)} check: shown once '
            f"{CALIBRATION_MIN_PICKS} names are graded ({graded} so far).</p>"
        )
    return f"<h4>{html.escape(title)}</h4>" + _table(
        ["Picks", "Count", "vs SPY", "Beat SPY"],
        [
            [
                html.escape(r["group"]),
                str(r["picks"]),
                f"<b>{r['excess_pct']:+.1f}%</b>",
                f"{r['beat_spy']:.0%}",
            ]
            for r in cal["rows"]
        ],
    )


def _scorecard_block(sc: dict[str, Any], title: str, when: str, noun: str) -> str:
    if not sc or not (sc["cohorts"] or sc["maturing"] or sc["unmeasured"]):
        return ""
    parts = [f"<h4>{html.escape(title)}</h4>"]
    overall = sc.get("overall_by_universe") or ([sc["overall"]] if sc["overall"] else [])
    rows = sc["cohorts"] + overall
    if rows:
        parts.append(
            _table(
                [when, "Count", "Avg return", "SPY", "vs SPY", "Beat SPY"],
                [
                    [
                        html.escape(c["cohort"]),
                        str(c["picks"]),
                        f"{c['return_pct']:+.1f}%",
                        f"{c['spy_pct']:+.1f}%",
                        f"<b>{c['excess_pct']:+.1f}%</b>",
                        f"{c['beat_spy']:.0%}",
                    ]
                    for c in rows
                ],
            )
        )
    notes = []
    if sc["maturing"]:
        notes.append(
            f"{sc['maturing']} {noun}{'s' if sc['maturing'] != 1 else ''} still inside "
            f"the six months; next results around {sc['next_due']:%b} {sc['next_due'].day}"
        )
    if sc["unmeasured"]:
        notes.append("no price to grade " + ", ".join(sc["unmeasured"]) + " (delisted or renamed?)")
    if notes:
        parts.append(
            '<p style="font-size:13px;color:#6b7280">' + html.escape("; ".join(notes)) + ".</p>"
        )
    return "".join(parts)


def _income_html(h: PortfolioHealth) -> str:
    inc = h.income
    if not (inc and (inc.get("forward_annual") or inc.get("received_12m"))):
        return ""
    parts = ["<h3>Dividend income</h3>"]
    yld = f" ({inc['yield_pct']:.2f}% of holdings)" if inc.get("yield_pct") else ""
    line = (
        f"About <b>{_money(inc['forward_annual'])}/yr</b> at current rates{yld}; "
        f"{_money(inc['received_12m'])} received over the last 12 months"
    )
    if inc.get("reinvested_12m"):
        line += f", {_money(inc['reinvested_12m'])} of it reinvested automatically"
    parts.append(f"<p>{line}.</p>")
    if inc.get("cash_12m"):
        where = (
            f" — consider putting it to work in {html.escape(h.add_on[0]['ticker'])}"
            if h.add_on
            else ""
        )
        parts.append(
            f"<p>{_money(inc['cash_12m'])} of dividends arrived as cash in "
            f"{html.escape(', '.join(inc.get('cash_accounts') or []))}{where}.</p>"
        )
    payers = [r for r in inc.get("rows") or [] if r["annual"]][:5]
    if payers:
        parts.append(
            _table(
                ["Ticker", "Per year", "Yield", "Last 12 months", "Reinvested"],
                [
                    [
                        html.escape(r["ticker"]),
                        _money(r["annual"]),
                        f"{r['yield_pct']:.2f}%" if r.get("yield_pct") else "—",
                        _money(r["received_12m"]),
                        {True: "yes", False: "no", None: "—"}[r["reinvested"]],
                    ]
                    for r in payers
                ],
            )
        )
    return "".join(parts)


def _reinvest_html(h: PortfolioHealth) -> str:
    if not h.reinvest:
        return ""
    from ..discover.planning.reinvest import format_idea

    return (
        "<h3>Where sale proceeds could go</h3>"
        "<p>Recent discover picks you don't hold, outside any over-cap sector: "
        + ", ".join(html.escape(format_idea(i)) for i in h.reinvest)
        + ".</p>"
    )


def _earnings_results_html(h: PortfolioHealth) -> str:
    if not h.earnings_results:
        return ""
    from ..discover.tracking.post_earnings import result_text

    return (
        "<h3>Earnings results (last 7 days)</h3>"
        + "<ul>"
        + "".join(f"<li>{html.escape(result_text(r))}</li>" for r in h.earnings_results)
        + "</ul>"
    )


def _upcoming_earnings_html(h: PortfolioHealth) -> str:
    if not h.earnings:
        return ""
    return "<h3>Earnings in the next 7 days</h3>" + _table(
        ["Ticker", "Date", "In"],
        [
            [
                html.escape(e["ticker"]),
                html.escape(e["earnings_date"]),
                f"{e['days_until']}d",
            ]
            for e in h.earnings
        ],
    )


def suggested_tickers(h: PortfolioHealth) -> list[str]:
    """Every stock the report proposes buying, in the order it proposes
    them: reinvestment destinations and tax-loss swaps alike."""
    out: list[str] = []
    for item in decision_items(h):
        ticker = item.get("reinvest_into")
        if ticker and ticker not in out and ticker not in h.values:
            out.append(ticker)
    for idea in h.reinvest:
        ticker = idea.get("ticker")
        if ticker and ticker not in out and ticker not in h.values:
            out.append(ticker)
    return out


def render_backlog_html(h: PortfolioHealth) -> str:
    """Contracted revenue not yet delivered, per holding that tags it.

    The only forward number in the report that is not an opinion: signed
    orders, disclosed to the SEC, with the date they were filed.
    """
    if not h.backlog:
        return ""
    from ..data.backlog import _money

    rows = []
    for ticker, rec in sorted(h.backlog.items(), key=lambda kv: -(kv[1].get("yoy_pct") or -999)):

        def pct(key: str, r: dict[str, Any] = rec) -> str:
            value = r.get(key)
            if value is None:
                return "—"
            colour = "#166534" if value > 0 else "#9c1010"
            return f'<span style="color:{colour}">{value:+.0f}%</span>'

        rows.append(
            [
                html.escape(ticker),
                _money(rec["value"]),
                pct("qoq_pct"),
                pct("yoy_pct"),
                html.escape(str(rec.get("period_end") or "—")),
            ]
        )
    parts = ["<h3>Contracted book (order backlog)</h3>"]
    parts.append(_table(["Ticker", "Book", "Quarter", "Year", "As of"], rows))
    parts.append(
        '<p style="font-size:13px;color:#6b7280">Revenue already under contract and not '
        "yet delivered, from each company's SEC filing. Quarterly, so it lags the price "
        "— and it is the one forward number here that is not somebody's forecast.</p>"
    )
    return "".join(parts)


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v:+.1f}%"


def render_standouts_html(h: PortfolioHealth) -> str:
    """Companies that beat, were rewarded and were revised up — found
    across the whole market, so most are not held."""
    if not h.standouts:
        return ""
    parts = [
        "<h3>Earnings standouts</h3>",
        '<p style="font-size:13px;color:#6b7280">Beat on EPS and revenue, the market '
        "rewarded it, analysts then raised next year's EPS estimate, and it is not a "
        "lone blip: it beat the quarter before too, with revenue up on a year ago. "
        "An idea to look at, not a buy signal: it still has to fit a 3-5 year hold."
        "</p>",
        _table(
            [
                "Ticker",
                "Reported",
                "EPS vs est.",
                "Revenue vs est.",
                "Reaction vs SPY",
                "Next-year EPS est. (30d)",
                "Beat the quarter before",
                "Revenue vs year ago",
                "Analysts since report",
            ],
            [
                [
                    html.escape(s["ticker"]) + (" (held)" if s["ticker"] in h.values else ""),
                    html.escape(s["report_date"]),
                    _pct(s.get("eps_surprise_pct")),
                    _pct(s.get("revenue_surprise_pct")),
                    _pct(s.get("reaction_pct")),
                    f"<b>{_pct(s.get('revision_pct'))}</b>",
                    ("yes" if s["prior_beats"] else "no") if s.get("prior_quarters") else "—",
                    _pct(s.get("revenue_yoy_pct")),
                    _analysts_cell(s.get("analysts")),
                ]
                for s in h.standouts
            ],
        ),
    ]
    for s in h.standouts:
        data = s.get("details")
        if data:
            parts.append(_stock_detail_html(s["ticker"], data))
        parts.append(_analyst_actions_html(s))
    return "".join(parts)


def render_insider_clusters_html(h: PortfolioHealth) -> str:
    """Several insiders buying their own stock with their own money."""
    if not h.insider_clusters:
        return ""
    return (
        "<h3>Insider buying</h3>"
        '<p style="font-size:13px;color:#6b7280">Two or more executives or directors each '
        "bought $10,000+ on the open market in the last 90 days. Over 2015-2026, S&amp;P 500 "
        "stocks like this beat SPY by about 9.5% on average over the next year (median +3%), against "
        "about 3% with no buying — promising, not proven, and graded in the scorecard "
        "below. An idea to look at, not a buy signal.</p>"
        + _table(
            ["Ticker", "Insiders buying", "Bought", "Who"],
            [
                [
                    html.escape(c["ticker"]) + (" (held)" if c["ticker"] in h.values else ""),
                    str(c["buyers"]),
                    _money(c["value_usd"]),
                    html.escape(", ".join(c["names"][:4]))
                    + (f" and {len(c['names']) - 4} more" if len(c["names"]) > 4 else ""),
                ]
                for c in h.insider_clusters
            ],
        )
    )


def render_fund_moves_html(h: PortfolioHealth) -> str:
    """Which tracked hedge funds added to or cut your holdings last quarter."""
    if not h.fund_moves:
        return ""
    from ..data.hedge_funds_13f import summarize

    periods = sorted({m["period"] for ms in h.fund_moves.values() for m in ms})
    as_of = periods[-1] if periods else "?"
    rows = [
        [html.escape(t), html.escape(summarize(ms))]
        for t, ms in sorted(h.fund_moves.items())
        if summarize(ms)
    ]
    if not rows:
        return ""
    return (
        "<h3>Hedge funds in your holdings (13F)</h3>"
        f'<p style="font-size:13px;color:#6b7280">From tracked funds\' filings for the '
        f"quarter ending {html.escape(as_of)} — positions up to 4½ months old when filed. "
        "Only moves in positions of 2%+ of a fund's portfolio; context, not a signal."
        "</p>" + _table(["Ticker", "Tracked funds"], rows)
    )


def _analysts_cell(a: dict[str, Any] | None) -> str:
    """'5 raised, 1 upgrade' — or a plain 'none' when no analyst has acted
    since the report (worth knowing: nobody has done the work yet)."""
    if not a or not a.get("count"):
        return "none"
    bits = [
        f"{a[k]} {label}"
        for k, label in (
            ("raised", "raised"),
            ("lowered", "lowered"),
            ("upgrades", "upgrade"),
            ("downgrades", "downgrade"),
            ("initiated", "new"),
        )
        if a.get(k)
    ]
    avg = a.get("avg_target_change_pct")
    if avg is not None:
        bits.append(f"targets {avg:+.0f}% avg")
    return html.escape(", ".join(bits) or f"{a['count']} maintained")


def _analyst_actions_html(s: dict[str, Any]) -> str:
    from ..data.analyst_actions import describe

    actions = (s.get("analysts") or {}).get("actions") or []
    if not actions:
        return ""
    shown = actions[:MAX_ANALYST_LINES]
    more = len(actions) - len(shown)
    lines = "".join(f"<li>{html.escape(describe(a))}</li>" for a in shown)
    tail = f"<li>and {more} more</li>" if more > 0 else ""
    return (
        f'<p style="font-size:13px;margin-bottom:2px"><b>{html.escape(s["ticker"])}: analyst '
        f'actions since the report</b></p><ul style="font-size:13px;margin-top:0">{lines}{tail}</ul>'
    )


def _stock_detail_html(ticker: str, data: dict[str, Any]) -> str:
    """Name, price facts, trends, chart and (when written) the long-term
    view — the look a holding's block gets."""
    name = data.get("name") or ticker
    bits = []
    for label, key in (
        ("Price", "price"),
        ("Today", "pct_today"),
        ("52w range", "range_52w"),
        ("P/E", "pe"),
        ("Analyst target", "analyst_target"),
        ("Dividend", "dividend_yield"),
    ):
        if key == "analyst_target" and target_summary(data):
            continue  # the target bar below says it, with the range
        value = data.get(key)
        if value:
            bits.append(f"{label} {html.escape(str(value))}")
    trends = [
        f"{label} {html.escape(str(data[key]))}"
        for label, key in (
            ("1mo", "trend_1mo"),
            ("3mo", "trend_3mo"),
            ("6mo", "trend_6mo"),
            ("1yr", "trend_1yr"),
        )
        if data.get(key)
    ]
    parts = [f"<h4>{html.escape(ticker)} — {html.escape(str(name))}</h4>"]
    if data.get("reason"):
        parts.append(f"<p>{html.escape(str(data['reason']))}</p>")
    if bits:
        parts.append(f'<p style="font-size:13px;color:#374151">{" · ".join(bits)}</p>')
    if trends:
        parts.append(f'<p style="font-size:13px;color:#6b7280">Trend: {" · ".join(trends)}</p>')
    if data.get("chart_cid"):
        parts.append(
            f'<img src="cid:{html.escape(str(data["chart_cid"]))}" '
            f'alt="{html.escape(ticker)} chart" style="max-width:100%">'
        )
    parts.append(analyst_target_html(data))
    if data.get("view"):
        parts.append(f"<p><b>Long-term view:</b> {html.escape(str(data['view']))}</p>")
    return "".join(parts)


def render_idea_details_html(h: PortfolioHealth) -> str:
    """The same look at a suggested stock that a holding gets.

    A holding comes with a chart, trend labels, a 52-week range and a
    valuation. An idea arrived as a ticker and one sentence — enough to
    recognize, not enough to act on. Charts are referenced by the same
    CID scheme the per-stock blocks use, so the image is inlined by the
    mail step exactly as a holding's is.
    """
    if not h.idea_details:
        return ""
    parts = ["<h3>Ideas for new money</h3>"]
    for ticker, data in h.idea_details.items():
        parts.append(_stock_detail_html(ticker, data))
    return "".join(parts)


def render_sector_rotation_html(h: PortfolioHealth) -> str:
    """What the market has rewarded over six months, and where you sit.

    The health block already says which sectors the portfolio is heavy
    in; this says which ones are working. Holdings are marked, so a
    concentration in a leading sector and one in a lagging sector are
    told apart at a glance.
    """
    returns = (h.sector_rotation or {}).get("returns_by_sector") or {}
    if not returns:
        return ""
    leaders = set((h.sector_rotation or {}).get("leaders") or [])
    laggards = set((h.sector_rotation or {}).get("laggards") or [])
    held_sectors = {s for s in h.sector_by_ticker.values() if s and s != "Unknown"}
    months = (h.sector_rotation or {}).get("lookback_months") or 6

    rows = []
    # `fetch_sector_returns` returns a FRACTION (0.214 = +21.4%) despite
    # its docstring saying "pct_return" — printing it raw read "+0.2%"
    # for a sector up a fifth.
    for sector, fraction in sorted(returns.items(), key=lambda kv: -kv[1]):
        pct = fraction * 100
        if sector in leaders:
            standing, colour = "leading", "#166534"
        elif sector in laggards:
            standing, colour = "lagging", "#9c1010"
        else:
            standing, colour = "middle", "#6b7280"
        rows.append(
            [
                html.escape(sector),
                f'<span style="color:{"#166534" if pct > 0 else "#9c1010"}">{pct:+.1f}%</span>',
                f'<span style="color:{colour}">{standing}</span>',
                "yes" if sector in held_sectors else "—",
            ]
        )
    parts = [f"<h3>Sector rotation ({months} months)</h3>"]
    parts.append(_table(["Sector", f"{months}mo", "Standing", "You hold it"], rows))
    parts.append(
        '<p style="font-size:13px;color:#6b7280">New money is steered away from a '
        "sector already at the concentration cap, so an idea outside the leadership "
        "can be a deliberate trade-off rather than a miss.</p>"
    )
    return "".join(parts)


def render_covered_calls_html(h: PortfolioHealth) -> str:
    """What is already promised, and how close it is to being taken.

    A covered call is not visible anywhere in a holdings table — the
    shares still show as owned — so without this the report implies a
    freedom of action the position does not have."""
    if not h.covered_calls:
        return ""
    rows = []
    for ticker, rec in sorted(h.covered_calls.items()):
        units = h.units.get(ticker) or 0
        value = h.values.get(ticker)
        committed = float(rec.get("shares_committed") or 0)
        strike = rec.get("lowest_strike")
        price = (value / units) if value and units else None
        to_strike = (strike / price - 1) * 100 if strike and price else None
        share = min(committed / units, 1.0) * 100 if units else None
        colour = "#9c1010" if (to_strike is not None and to_strike <= ASSIGNMENT_WATCH_PCT) else ""
        rows.append(
            [
                html.escape(ticker),
                f"{rec['contracts']}",
                f"{committed:,.0f}" + (f" ({share:.0f}%)" if share is not None else ""),
                f"${strike:,.0f}" if strike else "—",
                (
                    f'<span style="color:{colour}">{to_strike:+.0f}%</span>'
                    if to_strike is not None
                    else "—"
                ),
                html.escape(str(rec.get("next_expiry") or "—")),
            ]
        )
    parts = ["<h3>Covered calls written</h3>"]
    parts.append(
        _table(["Ticker", "Calls", "Shares promised", "Strike", "To strike", "Expiry"], rows)
    )
    parts.append(
        '<p style="font-size:13px;color:#6b7280">Shares backing a call cannot be sold '
        "without buying it back first. A position at or above its strike gets called "
        "away at expiry.</p>"
    )
    return "".join(parts)


def render_world_markets_html(h: PortfolioHealth) -> str:
    """The exchanges that traded before New York, and what they say about
    what is held. Trailing columns lead; the overnight move is last,
    because one session is not a reason to touch a 3-5 year position."""
    rows = h.world_markets
    if not rows:
        return ""
    from ..data.world_markets import world_signals

    def cell(row: dict[str, Any], window: str) -> str:
        value = row.get(window)
        if value is None:
            return "—"
        color = "#166534" if value > 0 else "#9c1010" if value < 0 else "#6b7280"
        return f'<span style="color:{color}">{value:+.1f}%</span>'

    parts = ["<h3>World markets</h3>"]
    parts.append(
        _table(
            ["Market", "Region", "6mo", "1y", "1mo", "1d"],
            [
                [
                    html.escape(str(r["name"])),
                    html.escape(str(r["region"])),
                    cell(r, "6mo"),
                    cell(r, "1y"),
                    cell(r, "1mo"),
                    cell(r, "1d"),
                ]
                for r in rows
            ],
        )
    )
    signals = world_signals(rows, set(h.values))
    for line in signals.holdings_context:
        parts.append(f'<p style="font-size:13px;color:#374151">{html.escape(line)}</p>')
    if signals.regime_breaks:
        parts.append(
            '<p style="font-size:13px;color:#9c1010">Down more than 10% over the year: '
            + html.escape("; ".join(signals.regime_breaks))
            + "</p>"
        )
    return "".join(parts)


# --- the short list ---------------------------------------------------------------

MAX_DECISIONS = 6


# Within this much of the strike, assignment stops being hypothetical
# and the shares are likely to be called away at expiry.
ASSIGNMENT_WATCH_PCT = 15.0


# One contract covers this many shares.
SHARES_PER_CONTRACT = 100


def call_headroom(h: PortfolioHealth) -> list[dict[str, Any]]:
    """Per account: shares not promised to a call, and what it would take
    to reach the next writable lot.

    Coverage is an account-level fact — 60 uncovered shares in one
    account and 60 in another are not a contract. `writable` is what
    could be sold today without buying anything; `shares_to_next_lot` is
    the shortfall when a position is one part-lot away from another call.
    """
    out = []
    for ticker, by_account in sorted(h.units_by_account.items()):
        written = (h.covered_calls.get(ticker) or {}).get("by_account") or {}
        units_total = h.units.get(ticker) or 0
        value = h.values.get(ticker)
        price = (value / units_total) if value and units_total else None
        for account, units in sorted(by_account.items()):
            promised = float(written.get(account, 0)) * SHARES_PER_CONTRACT
            uncovered = units - promised
            # Fractional dust left over from a DRIP is not headroom.
            if uncovered < 1:
                continue
            writable = int(uncovered // SHARES_PER_CONTRACT)
            shortfall = (SHARES_PER_CONTRACT - (uncovered % SHARES_PER_CONTRACT)) % (
                SHARES_PER_CONTRACT
            )
            approved = not h.options_accounts or account in h.options_accounts
            out.append(
                {
                    "ticker": ticker,
                    "account": account,
                    "units": units,
                    "uncovered": uncovered,
                    "writable_contracts": writable,
                    "shares_to_next_lot": shortfall,
                    "cost_to_next_lot": (shortfall * price) if price and shortfall else None,
                    "options_approved": approved,
                }
            )
    return out


def blocked_headroom(h: PortfolioHealth) -> list[dict[str, Any]]:
    """Uncovered shares sitting in an account that cannot trade options.

    Silence here would read as "nothing to do", when the truth is that
    the shares are there and the paperwork is not: the Schwab HSA needs
    an options application before its 73 BE shares can back anything.
    One line per account, not per holding, so the ask stays a single
    piece of paperwork.
    """
    by_account: dict[str, list[dict[str, Any]]] = {}
    for row in call_headroom(h):
        if row["options_approved"]:
            continue
        by_account.setdefault(row["account"], []).append(row)

    out = []
    for account, rows in sorted(by_account.items()):
        writable = sum(r["writable_contracts"] for r in rows)
        closest = min(rows, key=lambda r: r["shares_to_next_lot"])
        if writable:
            what = f"{writable} contract(s) could be written on shares already held there"
        elif closest["cost_to_next_lot"]:
            what = (
                f"{closest['ticker']} is {closest['shares_to_next_lot']:,.0f} shares "
                f"(~${closest['cost_to_next_lot']:,.0f}) from a writable lot"
            )
        else:
            continue
        out.append(
            {
                "ticker": closest["ticker"],
                "account": account,
                "text": (
                    f"{account} is not approved for options, so {what} — the premium is "
                    f"behind an options application, not behind the market."
                ),
            }
        )
    return out


def headroom_clause(h: PortfolioHealth, ticker: str) -> str:
    """What buying more of `ticker` would unlock, for a new-money idea.

    A part-lot earns nothing: 62 uncovered AVGO shares are 62 shares of
    upside, while 100 are a contract. Naming the shortfall turns "add on
    weakness" into a decision with a second payoff attached.
    """
    # Only accounts that can actually write the call. Naming a lot in an
    # account without options approval is an instruction that cannot be
    # followed.
    rows = [r for r in call_headroom(h) if r["ticker"] == ticker and r["options_approved"]]
    if not rows:
        return ""
    # The account closest to completing a lot is the one worth topping up.
    best = min(rows, key=lambda r: r["shares_to_next_lot"])
    if best["writable_contracts"]:
        return (
            f" {best['uncovered']:,.0f} shares in {best['account']} are uncovered — enough to "
            f"write {best['writable_contracts']} more call(s) on what you already hold."
        )
    if not best["shares_to_next_lot"]:
        return ""
    cost = f" (~${best['cost_to_next_lot']:,.0f})" if best["cost_to_next_lot"] else ""
    return (
        f" {best['shares_to_next_lot']:,.0f} more shares in {best['account']}{cost} would "
        f"complete a round lot you could write another covered call against."
    )


# A book moving less than this either way is noise, not evidence.
BACKLOG_MATERIAL_PCT = 10.0


def backlog_clause(h: PortfolioHealth, ticker: str) -> str:
    """What the order book says about a holding being sold, or "".

    Stated in whichever direction it points. A growing book beside a
    broken-looking chart is the case for waiting; a shrinking one is the
    strongest confirmation a sale can have, and leaving that out would
    make this a bull-only footnote.
    """
    from ..data.backlog import backlog_note

    rec = h.backlog.get(ticker)
    if not rec:
        return ""
    move = rec.get("yoy_pct")
    if move is None:
        move = rec.get("qoq_pct")
    if move is None or abs(move) < BACKLOG_MATERIAL_PCT:
        return ""
    note = backlog_note(rec)
    if not note:
        return ""
    lead = (
        "Against that, the order book is growing"
        if move > 0
        else "The order book agrees: it is shrinking"
    )
    return f" {lead} — {note}."


def covered_call_clause(h: PortfolioHealth, ticker: str) -> str:
    """What an open short call adds to a decision to sell `ticker`.

    Empty when nothing is written against it. Otherwise it says how much
    of the position is promised and what closing it would take, because
    "sell NVDA" is a different instruction when all 401 shares back four
    calls.
    """
    rec = h.covered_calls.get(ticker)
    if not rec or not rec.get("contracts"):
        return ""
    committed = float(rec.get("shares_committed") or 0)
    held = float(h.units.get(ticker) or 0)
    share = f"{min(committed / held, 1.0) * 100:.0f}% of" if held else ""
    strike = rec.get("lowest_strike")
    where = f" at ${strike:,.0f}" if strike else ""
    expiry = rec.get("next_expiry")
    until = f" through {expiry}" if expiry else ""
    return (
        f" Note {rec['contracts']} covered call(s) on {ticker}: {committed:,.0f} shares "
        f"({share} the position){where}{until} are already promised, so selling means "
        f"buying those back first or waiting for assignment."
    )


def assignment_items(h: PortfolioHealth) -> list[dict[str, Any]]:
    """Positions close enough to a written strike to be called away.

    A 3-5 year holder's risk here is not a loss, it is losing the
    position: assignment ends the compounding and, in a taxable account,
    realizes the gain on someone else's schedule.
    """
    out = []
    for ticker, rec in sorted(h.covered_calls.items()):
        strike = rec.get("lowest_strike")
        units = h.units.get(ticker) or 0
        value = h.values.get(ticker)
        if not strike or not units or not value:
            continue
        price = value / units
        to_strike = (strike / price - 1) * 100
        if to_strike > ASSIGNMENT_WATCH_PCT or to_strike < 0:
            continue
        committed = float(rec.get("shares_committed") or 0)
        out.append(
            {
                "ticker": ticker,
                "to_strike_pct": to_strike,
                "text": (
                    f"{ticker} is {to_strike:.0f}% below your ${strike:,.0f} strike expiring "
                    f"{rec.get('next_expiry')}: a rally through it calls away {committed:,.0f} "
                    f"shares."
                    # A costed roll when one was found, so "roll it up and
                    # out" is an instruction rather than a direction.
                    + (
                        f" {h.roll_ideas[ticker]}"
                        if h.roll_ideas.get(ticker)
                        else " Roll the call up or out if you mean to keep them."
                    )
                ),
            }
        )
    return out


def decision_items(h: PortfolioHealth) -> list[dict[str, Any]]:
    """Everything above, reduced to one line per decision, most urgent first
    (priority 1 = act today). The email leads with the top MAX_DECISIONS.

    Holdings are long-term (3-5 year) investments: only a broken business
    thesis is a reason to sell. Price drops ask for a thesis re-check, and
    upcoming earnings or a pick past its bull case are information, not
    something to trade on."""
    dest = _SaleDestinations(h)
    items = [
        *_account_items(h),
        *_option_items(h),
        *_drawdown_items(h, dest),
        *_thesis_items(h, dest),
        *_earnings_items(h),
        *_harvest_items(h, dest),
        *_add_on_items(h),
        *_sector_items(h),
        *_concentration_items(h),
    ]
    items.sort(key=lambda i: i["priority"])
    return items


def _item(
    priority: int, ticker: str | None, label: str, text: str, reinvest_into: str | None = None
) -> dict[str, Any]:
    return {
        "priority": priority,
        "ticker": ticker,
        "label": label,
        "text": text,
        "reinvest_into": reinvest_into,
    }


class _SaleDestinations:
    """Where each suggested sale's money could go. Each sale gets its own
    idea while they last, then they repeat."""

    def __init__(self, h: PortfolioHealth) -> None:
        self._dest = (
            {t: h.reinvest[i % len(h.reinvest)] for i, t in enumerate(_sale_items(h))}
            if (h.reinvest)
            else {}
        )

    def ticker(self, ticker: str) -> str | None:
        idea = self._dest.get(ticker)
        return idea["ticker"] if idea else None

    def clause(self, ticker: str, amount: float | None, *, conditional: bool = False) -> str:
        from ..discover.planning.reinvest import format_idea

        idea = self._dest.get(ticker)
        if idea is None:
            return ""
        money = f"the ~{_money(amount)}" if amount else "the proceeds"
        lead = " If you do sell, reinvest" if conditional else " Reinvest"
        return f"{lead} {money} in {format_idea(idea)}."


def _account_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    for note in h.stale_accounts:
        yield _item(1, None, "STALE DATA", f"Reconnect the account: {note}.")


def _option_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    for item in assignment_items(h):
        yield _item(3, item["ticker"], "CALL ASSIGNMENT", item["text"])
    for row in blocked_headroom(h):
        yield _item(4, row["ticker"], "OPTIONS NOT APPROVED", row["text"])
    for row in call_headroom(h):
        if not row["writable_contracts"] or not row["options_approved"]:
            continue
        yield _item(
            4,
            row["ticker"],
            "CALL HEADROOM",
            f"{row['uncovered']:,.0f} {row['ticker']} shares in {row['account']} back no call: "
            f"{row['writable_contracts']} contract(s) could be written against shares you "
            f"already own.",
        )


def _drawdown_items(h: PortfolioHealth, dest: _SaleDestinations) -> Iterator[dict[str, Any]]:
    for r in h.drawdowns:
        yield _item(
            2,
            r["ticker"],
            "DRAWDOWN",
            f"Re-check the long-term thesis for {r['ticker']}: {r['pnl_pct']:+.1f}% from cost. "
            f"A lower price alone isn't a reason to sell — sell only if the business case "
            f"has broken."
            + backlog_clause(h, r["ticker"])
            + covered_call_clause(h, r["ticker"])
            + dest.clause(r["ticker"], r.get("value"), conditional=True),
            dest.ticker(r["ticker"]),
        )


def _thesis_items(h: PortfolioHealth, dest: _SaleDestinations) -> Iterator[dict[str, Any]]:
    for c in h.thesis:
        reason = next((s["text"] for s in c["signals"] if s["severity"] != "info"), "")
        if c["status"] == "BROKEN":
            yield _item(
                1,
                c["ticker"],
                "BROKEN",
                f"Consider selling {c['ticker']}: long-term thesis broken — {reason}."
                + backlog_clause(h, c["ticker"])
                + covered_call_clause(h, c["ticker"])
                + dest.clause(c["ticker"], h.values.get(c["ticker"])),
                dest.ticker(c["ticker"]),
            )
        elif c["status"] == "TARGET HIT":
            yield _item(
                4,
                c["ticker"],
                "TARGET HIT",
                f"{c['ticker']} is {c['return_pct']:+.1f}% since the pick, past its bull case — "
                f"re-check the valuation; trim only if it has grown too large a share."
                + covered_call_clause(h, c["ticker"]),
            )
        else:
            yield _item(4, c["ticker"], "WATCH", f"Keep an eye on {c['ticker']}: {reason}.")


def _earnings_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    from ..discover.tracking.post_earnings import result_text

    for r in h.earnings_results:
        lowering = r["direction"] == "lowering"
        yield _item(
            2 if lowering else 4,
            r["ticker"],
            "EARNINGS CUT" if lowering else "EARNINGS",
            result_text(r),
        )
    for e in h.earnings:
        yield _item(
            4,
            e["ticker"],
            "EARNINGS",
            f"{e['ticker']} reports {e['earnings_date']} (in {e['days_until']}d) — nothing to "
            f"do before the print; check the results against the long-term thesis.",
        )


def _harvest_items(h: PortfolioHealth, dest: _SaleDestinations) -> Iterator[dict[str, Any]]:
    for c in h.harvest:
        wash = (
            f"; recent purchase — a loss sale before {c['wash_sale_until']} may be a wash sale"
            if c.get("wash_sale_until")
            else ""
        )
        slice_value = (c.get("units") or 0) * (c.get("price") or 0)
        swaps = c.get("swap_candidates") or []
        if swaps:
            where = (
                f" To keep similar exposure, buy {swaps[0]} (same sector, not the same "
                f"stock) with the ~{_money(slice_value)}."
            )
        else:
            where = dest.clause(c["ticker"], slice_value)
        yield _item(
            3,
            c["ticker"],
            "TAX LOSS",
            f"Tax-loss option: selling {c['ticker']} in {c['account']} realizes "
            f"{_money(c['loss_usd'])} (~{_money(c['est_tax_saving_usd'])} tax saved){wash}."
            + backlog_clause(h, c["ticker"])
            + covered_call_clause(h, c["ticker"])
            + where,
            swaps[0] if swaps else dest.ticker(c["ticker"]),
        )


def _add_on_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    for a in h.add_on:
        yield _item(
            4,
            a["ticker"],
            "ADD ON DIP",
            f"{a['ticker']} is {-a['off_high_pct']:.0f}% below its 52-week high with its "
            f"long-term case intact — a candidate for new money." + headroom_clause(h, a["ticker"]),
        )


def _tax_free_accounts(h: PortfolioHealth, tickers: list[str]) -> list[str]:
    """Accounts holding any of `tickers` where a sale owes no tax."""
    marks = ("IRA", "401", "HSA", "ROTH")
    out: list[str] = []
    for t in tickers:
        for acct in h.units_by_account.get(t, {}):
            if any(m in acct.upper() for m in marks) and acct not in out:
                out.append(acct)
    return out


def _concentration_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    c = h.concentration
    core = c.get("core_fund") or "the core index fund"
    for g in c.get("groups") or []:
        if not g.get("over"):
            continue
        names = ", ".join(g["tickers"][:5]) + (
            f" +{len(g['tickers']) - 5} more" if len(g["tickers"]) > 5 else ""
        )
        worst = g.get("worst_drop_pct")
        where = _tax_free_accounts(h, g["tickers"])
        yield _item(
            3 if c.get("group_trims") else 4,
            None,
            "CONCENTRATED",
            f"{names} move together and are {g['pct']:.0f}% of the portfolio (cap "
            f"{c['max_group_pct']:g}%)"
            + (
                f"; their worst fall this past year, {worst:.0f}%, would cost "
                f"{_money(g['loss_at_worst_usd'])} at today's size"
                if worst
                else ""
            )
            + (
                f". Trim ~{_money(g['trim_usd'])} toward the cap over the next rebalances"
                + (f", in {', '.join(where)} first (no tax)" if where else "")
                + f", into {core}. Sizing, not a verdict on the companies."
                if c.get("group_trims")
                else f". No sale suggested: put new money into {core} and holdings outside "
                "this group, not into it, until it is back under the cap."
            ),
        )
    for v in c.get("vol_caps") or []:
        if v.get("over"):
            yield _item(
                3,
                v["ticker"],
                "TOO VOLATILE",
                f"{v['ticker']} swings {v['vol_pct']:.0f}% a year and is {v['pct']:.0f}% of the "
                f"portfolio; a stock that volatile is capped at {v['cap_pct']:g}%. Trim "
                f"~{_money(v['trim_usd'])} at the next rebalance.",
            )


def _sector_items(h: PortfolioHealth) -> Iterator[dict[str, Any]]:
    for t in h.sector_trends:
        names = ", ".join(f"{x['ticker']} (Composite {x['composite']})" for x in t["holdings"][:3])
        why = f" ({t['reasons']})" if t["reasons"] else ""
        if t["status"] == "Correction":
            yield _item(
                2,
                None,
                "SECTOR CORRECTION",
                f"{t['sector']} is in a correction{why}; it is {t['pct']:.0f}% of your holdings. "
                f"Stop adding new money there and consider trimming its weakest names"
                + (f": {names}." if names else "."),
            )
        elif t["status"] == "Caution":
            yield _item(
                3,
                None,
                "SECTOR CAUTION",
                f"{t['sector']} turned cautious{why}; it is {t['pct']:.0f}% of your holdings. "
                "Hold off adding new money there until it recovers"
                + (f"; weakest there: {names}." if names else "."),
            )
    for r in h.sectors:
        if r["over"]:
            yield _item(
                4,
                None,
                "OVER CAP",
                f"Don't add to {r['sector']}: already {r['pct']:.0f}% of holdings "
                f"(cap {h.max_sector_pct:.0f}%).",
            )


# Decision labels that are advice worth grading later, as ledger actions.
_LEDGER_ACTIONS = {
    "BROKEN": "SELL",
    "CALL ASSIGNMENT": "REVIEW",
    "DRAWDOWN": "REVIEW",
    "TAX LOSS": "TAX_LOSS",
    "EARNINGS CUT": "REVIEW",
}


def suggestion_rows(h: PortfolioHealth, *, today: str) -> list[dict[str, Any]]:
    """Today's actionable decision lines as `suggestions` rows, for the
    quarterly review to grade."""
    rows = []
    for i in decision_items(h):
        action = _LEDGER_ACTIONS.get(i["label"])
        t = i["ticker"]
        if action is None or not t:
            continue
        units = h.units.get(t)
        rows.append(
            {
                "suggested_on": today,
                "source": "daily",
                "action": action,
                "ticker": t,
                "detail": i["text"],
                "price": h.values[t] / units if units and t in h.values else None,
                "units_held": units,
                "reinvest_into": i["reinvest_into"],
            }
        )
    # An earnings standout not held is an idea the email put in front of the
    # user; kept so it can be graded like a pick (quarterly review, and the
    # daily scorecard six months on). The ledger keeps one row per day, and
    # both graders use the first.
    for st in h.standouts:
        t = st["ticker"]
        if t in h.values:
            continue
        rows.append(
            {
                "suggested_on": today,
                "source": "daily",
                "action": "STANDOUT",
                "ticker": t,
                "detail": (
                    f"Earnings standout: EPS {_pct(st.get('eps_surprise_pct'))} and revenue "
                    f"{_pct(st.get('revenue_surprise_pct'))} vs estimates, "
                    f"{_pct(st.get('reaction_pct'))} vs SPY on the report, next-year EPS "
                    f"estimate {_pct(st.get('revision_pct'))}"
                ),
                "price": None,
                "units_held": None,
                "reinvest_into": None,
            }
        )
    for c in h.insider_clusters:
        t = c["ticker"]
        if t in h.values:
            continue
        rows.append(
            {
                "suggested_on": today,
                "source": "daily",
                "action": "INSIDER_BUYS",
                "ticker": t,
                "detail": (
                    f"{c['buyers']} insiders bought {_money(c['value_usd'])} on the open "
                    f"market in 90 days: {', '.join(c['names'][:4])}"
                ),
                "price": None,
                "units_held": None,
                "reinvest_into": None,
            }
        )
    return rows


def flagged_tickers(h: PortfolioHealth) -> list[str]:
    """Tickers with a decision item, most urgent first (for ordering the
    per-stock sections of the email)."""
    seen: list[str] = []
    for i in decision_items(h):
        if i["ticker"] and i["ticker"] not in seen:
            seen.append(i["ticker"])
    return seen


def render_decisions_html(h: PortfolioHealth) -> str:
    items = decision_items(h)
    if not items:
        return (
            '<section class="decide"><h2>Decide today</h2>'
            '<p class="health-strip">Nothing needs a decision today.</p></section>'
        )
    shown = items[:MAX_DECISIONS]
    lis = "".join(
        f'<li style="margin:6px 0">{_badge(i["label"])} {html.escape(i["text"])}</li>'
        for i in shown
    )
    more = (
        f'<p style="font-size:13px;color:#6b7280">+{len(items) - len(shown)} lower-priority '
        f"item(s) in Portfolio health below.</p>"
        if len(items) > len(shown)
        else ""
    )
    return f'<section class="decide"><h2>Decide today</h2><ol style="padding-left:20px">{lis}</ol>{more}</section>'


# Priority 4 items (thesis on watch, past the bull case, earnings coming,
# sector already over the cap) are information rather than something to
# act on today.
ACTION_PRIORITY = 3


def decision_count(h: PortfolioHealth) -> int:
    """How many items need action (priority 1-3) — the number in the subject."""
    return sum(1 for i in decision_items(h) if i["priority"] <= ACTION_PRIORITY)
