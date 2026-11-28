"""Stand-alone sections of the weekly email beside the health block: ideas
and standouts with their charts and views, insider clusters, hedge-fund
moves, contracted backlog, sector rotation, covered calls and world markets."""

from __future__ import annotations

import html
from typing import Any

from ..discover.reports.target_bar import analyst_target_html, target_summary
from .decisions import ASSIGNMENT_WATCH_PCT, decision_items
from .health import PortfolioHealth
from .health_format import fmt_money, fmt_pct, table

MAX_ANALYST_LINES = 6  # per standout, newest first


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
    from ..data.backlog import money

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
                money(rec["value"]),
                pct("qoq_pct"),
                pct("yoy_pct"),
                html.escape(str(rec.get("period_end") or "—")),
            ]
        )
    parts = ["<h3>Contracted book (order backlog)</h3>"]
    parts.append(table(["Ticker", "Book", "Quarter", "Year", "As of"], rows))
    parts.append(
        '<p style="font-size:13px;color:#6b7280">Revenue already under contract and not '
        "yet delivered, from each company's SEC filing. Quarterly, so it lags the price "
        "— and it is the one forward number here that is not somebody's forecast.</p>"
    )
    return "".join(parts)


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
        table(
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
                    fmt_pct(s.get("eps_surprise_pct")),
                    fmt_pct(s.get("revenue_surprise_pct")),
                    fmt_pct(s.get("reaction_pct")),
                    f"<b>{fmt_pct(s.get('revision_pct'))}</b>",
                    ("yes" if s["prior_beats"] else "no") if s.get("prior_quarters") else "—",
                    fmt_pct(s.get("revenue_yoy_pct")),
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
        + table(
            ["Ticker", "Insiders buying", "Bought", "Who"],
            [
                [
                    html.escape(c["ticker"]) + (" (held)" if c["ticker"] in h.values else ""),
                    str(c["buyers"]),
                    fmt_money(c["value_usd"]),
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
        "</p>" + table(["Ticker", "Tracked funds"], rows)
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
    parts.append(table(["Sector", f"{months}mo", "Standing", "You hold it"], rows))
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
        table(["Ticker", "Calls", "Shares promised", "Strike", "To strike", "Expiry"], rows)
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
        table(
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
