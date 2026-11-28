"""The weekly email's "Decide today" list: every check reduced to one line
per decision, most urgent first, each sale naming where its money could go
(and what a written call or the order book adds); also the rows kept for
the quarterly review."""

from __future__ import annotations

import html
from collections.abc import Iterator
from typing import Any

from .health import PortfolioHealth, sale_items
from .health_format import fmt_money, fmt_pct, status_badge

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
            {t: h.reinvest[i % len(h.reinvest)] for i, t in enumerate(sale_items(h))}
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
        money = f"the ~{fmt_money(amount)}" if amount else "the proceeds"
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
                f"stock) with the ~{fmt_money(slice_value)}."
            )
        else:
            where = dest.clause(c["ticker"], slice_value)
        yield _item(
            3,
            c["ticker"],
            "TAX LOSS",
            f"Tax-loss option: selling {c['ticker']} in {c['account']} realizes "
            f"{fmt_money(c['loss_usd'])} (~{fmt_money(c['est_tax_saving_usd'])} tax saved){wash}."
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
                f"{fmt_money(g['loss_at_worst_usd'])} at today's size"
                if worst
                else ""
            )
            + (
                f". Trim ~{fmt_money(g['trim_usd'])} toward the cap over the next rebalances"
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
                f"~{fmt_money(v['trim_usd'])} at the next rebalance.",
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
                    f"Earnings standout: EPS {fmt_pct(st.get('eps_surprise_pct'))} and revenue "
                    f"{fmt_pct(st.get('revenue_surprise_pct'))} vs estimates, "
                    f"{fmt_pct(st.get('reaction_pct'))} vs SPY on the report, next-year EPS "
                    f"estimate {fmt_pct(st.get('revision_pct'))}"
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
                    f"{c['buyers']} insiders bought {fmt_money(c['value_usd'])} on the open "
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
        f'<li style="margin:6px 0">{status_badge(i["label"])} {html.escape(i["text"])}</li>'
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
