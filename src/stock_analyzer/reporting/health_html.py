"""The weekly email's "Portfolio health" section, rendered from a
PortfolioHealth (reporting/health.py): risk strip, concentration, goal pace,
the last rebalance plan's follow-up, snapshot, drawdowns, sector trends, thesis checks, harvest, add-on, income,
pick scorecard and earnings."""

from __future__ import annotations

import html
from typing import Any

from .health import GOAL_PACE_WARN, PortfolioHealth
from .health_format import fmt_money, status_badge, table
from .weekly_sections import (
    render_backlog_html,
    render_covered_calls_html,
    render_fund_moves_html,
    render_idea_details_html,
    render_insider_clusters_html,
    render_sector_rotation_html,
    render_standouts_html,
    render_world_markets_html,
)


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
        _follow_through_html(h),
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
            f"<b>{d['pct']:.1f}% below</b> the {fmt_money(d['peak'])} high of "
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
                status_badge("CONCENTRATED"),
                html.escape(", ".join(g["tickers"])),
                f"{g['pct']:.0f}% (cap {c['max_group_pct']:g}%)",
                (f"-{worst:.0f}% / {fmt_money(-g['loss_at_worst_usd'])}" if worst else "—"),
                fmt_money(g["trim_usd"]),
            ]
        )
    for v in vols:
        rows.append(
            [
                status_badge("TOO VOLATILE"),
                f"{html.escape(v['ticker'])} (swings {v['vol_pct']:.0f}%/yr)",
                f"{v['pct']:.0f}% (cap {v['cap_pct']:g}%)",
                "—",
                fmt_money(v["trim_usd"]),
            ]
        )
    return (
        "<h3>Concentration: how much rides on one bet</h3>"
        + table(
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


_FOLLOW_LABELS = {"done": "Done", "partly": "Partly done", "not yet": "Not yet", "unknown": "—"}
PLAN_TEXT_CHARS = 140


def _follow_through_html(h: PortfolioHealth) -> str:
    """The latest rebalance plan, action by action, with what the trades
    since show. Neutral on purpose: every status gets the same grey badge,
    and nothing here is new advice."""
    ft = h.follow_through
    actions = ft.get("actions") or []
    if not actions:
        return ""
    when = f"{ft['day']:%b} {ft['day'].day}"
    if all(a["status"] == "done" for a in actions):
        n = len(actions)
        return (
            '<p style="font-size:13px;color:#6b7280">Everything in the '
            f"{when} rebalance plan has been carried out ({n} action{'s' if n != 1 else ''}).</p>"
        )

    def plan_text(detail: str) -> str:
        if len(detail) <= PLAN_TEXT_CHARS:
            return detail
        return detail[: PLAN_TEXT_CHARS - 1].rsplit(" ", 1)[0] + "…"

    rows = [
        [
            html.escape(a["action"].replace("_", " ").capitalize()),
            f"<b>{html.escape(a['ticker'])}</b>",
            html.escape(plan_text(a.get("detail") or "")),
            status_badge(_FOLLOW_LABELS.get(a["status"], "—"))
            + (f" <small>{html.escape(a['progress'])}</small>" if a.get("progress") else ""),
        ]
        for a in actions
    ]
    return (
        f"<h3>The {when} rebalance plan so far</h3>"
        + table(["Action", "Stock", "The plan", "Since then"], rows)
        + '<p style="font-size:13px;color:#6b7280">From your broker&#39;s trade records since '
        "the plan. A record, not a reminder: an action you decided against stays listed "
        "until the next rebalance replaces the plan.</p>"
    )


def _snapshot_html(h: PortfolioHealth) -> str:
    s = h.snapshot
    if not s:
        return ""
    color = "#0e6432" if s["unrealized"] >= 0 else "#9c1010"
    return (
        '<p class="health-strip">'
        f"<b>{fmt_money(s['value'])}</b> across {int(s['positions'])} positions · unrealized "
        f'<b style="color:{color}">{fmt_money(s["unrealized"])} ({s["unrealized_pct"]:+.1f}%)</b></p>'
    )


def _drawdowns_html(h: PortfolioHealth) -> str:
    if not h.drawdowns:
        return ""
    return "<h3>Down 20%+ from cost: re-check the long-term thesis</h3>" + table(
        ["", "Ticker", "From cost"],
        [
            [status_badge("DRAWDOWN"), html.escape(r["ticker"]), f"{r['pnl_pct']:+.1f}%"]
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
                status_badge("RE-CHECK"),
                html.escape(c["ticker"]),
                html.escape("; ".join(c["reasons"])),
                html.escape(f"{alt['ticker']} (Composite {alt['composite']}, {alt['industry']})")
                if alt
                else "—",
            ]
        )
    return "<h3>Market turned on these: re-check the thesis (not a sell signal)</h3>" + table(
        ["", "Ticker", "What changed", "Strongest in its group you don’t own"], rows
    )


def _thesis_html(h: PortfolioHealth) -> str:
    if not h.thesis:
        return ""
    return "<h3>Held former picks: thesis check</h3>" + table(
        ["", "Ticker", "Since pick", "vs SPY", "Why"],
        [
            [
                status_badge(c["status"]),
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
    return "<h3>Sector weight above the cap</h3>" + table(
        ["", "Sector", "Share of holdings"],
        [[status_badge("OVER CAP"), html.escape(r["sector"]), f"{r['pct']:.1f}%"] for r in over],
    )


def _harvest_html(h: PortfolioHealth) -> str:
    if not h.harvest:
        return ""
    return "<h3>Tax-loss harvesting candidates</h3>" + table(
        ["Ticker", "Account", "Loss", "Est. tax saving", "Note"],
        [
            [
                html.escape(c["ticker"]),
                html.escape(c["account"]),
                f"{fmt_money(c['loss_usd'])} ({c['loss_pct']:+.1f}%)",
                f"~{fmt_money(c['est_tax_saving_usd'])}",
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
    return "<h3>Add on weakness (long-term case intact)</h3>" + table(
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
        vs_screen_html(sc.get("vs_screen") or []),
        interim_html(sc.get("interim") or {}),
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


def vs_screen_html(rows: list[dict[str, Any]]) -> str:
    """Picks against the screen's own top names and its whole pool."""
    from ..discover.tracking.pick_scorecard import SCREEN_TOP

    return _screen_table(
        rows,
        "Picks vs the screen they came from",
        "Average return over SPY, and how many beat "
        f"it. The evidence top {SCREEN_TOP} ranks only on signals that held up when tested "
        "(contracted backlog growth, gross profitability, insider-buying clusters) and the "
        "model never sees it. If the picks keep trailing either, the model step is not "
        "adding to what measured evidence already chose.",
    )


def interim_html(interim: dict[str, Any]) -> str:
    """The picks still inside their six months, marked to date — the same
    table, said plainly to be a first look and not a result."""
    rows = interim.get("rows") or []
    if not rows:
        return ""
    as_of, due = interim["as_of"], interim["next_due"]
    return _screen_table(
        rows,
        "Not graded yet: the maturing picks so far",
        f"Marked to the {as_of:%b} {as_of.day} close from the first close after each pick, "
        "against SPY over the same days. A first look, not a result: a few months say "
        "little about a 3-5 year holding, and the screen's own choices sit beside the "
        "picks so a market that lifts or sinks everything isn't read as skill. Each "
        f"is graded at six months, the first around {due:%b} {due.day}.",
    )


def _screen_table(rows: list[dict[str, Any]], title: str, note: str) -> str:
    if not rows:
        return ""
    from ..discover.tracking.pick_scorecard import SCREEN_TOP

    def cell(c: dict[str, Any] | None) -> str:
        if c is None:
            return "—"
        return f"{c['excess_pct']:+.1f}% <small>({c['beat_spy']:.0%} of {c['picks']})</small>"

    return (
        f"<h4>{html.escape(title)}</h4>"
        + table(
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
        + f'<p style="font-size:13px;color:#6b7280">{html.escape(note, quote=False)}</p>'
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
    return f"<h4>{html.escape(title)}</h4>" + table(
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
            table(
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
        f"About <b>{fmt_money(inc['forward_annual'])}/yr</b> at current rates{yld}; "
        f"{fmt_money(inc['received_12m'])} received over the last 12 months"
    )
    if inc.get("reinvested_12m"):
        line += f", {fmt_money(inc['reinvested_12m'])} of it reinvested automatically"
    parts.append(f"<p>{line}.</p>")
    if inc.get("cash_12m"):
        where = (
            f" — consider putting it to work in {html.escape(h.add_on[0]['ticker'])}"
            if h.add_on
            else ""
        )
        parts.append(
            f"<p>{fmt_money(inc['cash_12m'])} of dividends arrived as cash in "
            f"{html.escape(', '.join(inc.get('cash_accounts') or []))}{where}.</p>"
        )
    payers = [r for r in inc.get("rows") or [] if r["annual"]][:5]
    if payers:
        parts.append(
            table(
                ["Ticker", "Per year", "Yield", "Last 12 months", "Reinvested"],
                [
                    [
                        html.escape(r["ticker"]),
                        fmt_money(r["annual"]),
                        f"{r['yield_pct']:.2f}%" if r.get("yield_pct") else "—",
                        fmt_money(r["received_12m"]),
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
    return "<h3>Earnings in the next 7 days</h3>" + table(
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
