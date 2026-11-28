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

This module computes the numbers (PortfolioHealth). Rendering lives
beside it: reporting/health_html.py (this block), reporting/decisions.py
(the "Decide today" list), reporting/weekly_sections.py (ideas, standouts,
rotation, covered calls, world markets) and reporting/health_format.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..logging import get_logger

logger = get_logger(__name__)

# SPY's long-run yearly return is about 10%; a goal that needs more than
# that from here is shown in red.
GOAL_PACE_WARN = 0.10

DRAWDOWN_REVIEW_PCT = -20.0  # discover/rebalance_holdings.flag_drawdown_reviews
EARNINGS_DAYS = 7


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


# --- the short list ---------------------------------------------------------------
