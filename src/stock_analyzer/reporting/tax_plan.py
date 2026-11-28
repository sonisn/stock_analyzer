"""HTML for the December tax-planner email (discover/tax/tax_planner.py)."""

from __future__ import annotations

import html
from datetime import date
from typing import Any

from .health_format import fmt_money, table


def render_tax_plan_html(
    *,
    year: int,
    taxable_accounts: list[str],
    realized: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    harvest: list[dict[str, Any]],
    soon: list[dict[str, Any]],
    last_day: date,
    worthless: list[dict[str, Any]] | None = None,
) -> str:
    from .html import report_page

    esc = html.escape
    parts = [
        f"<p>Taxable accounts: {esc(', '.join(taxable_accounts) or 'none found')}. "
        f"Losses must be realized by <b>{last_day:%a %b %d}</b> (the year's last trading "
        "day) to count for this year. Estimates only — check them with your tax "
        "professional.</p>"
    ]

    parts.append(_realized_html(realized, summary))
    parts.append(_harvest_html(harvest, summary))
    if worthless:
        parts.append(_worthless_html(worthless))
    parts.append(_wait_for_long_term_html(soon))
    return report_page(f"Tax planner — {year}", "".join(parts))


def _realized_html(realized: dict[str, dict[str, Any]], s: dict[str, Any]) -> str:
    esc = html.escape
    parts = ["<h2>Realized so far this year (estimate)</h2>"]
    parts.append(
        f"<p>Short-term <b>{fmt_money(s['short_term'])}</b> · long-term "
        f"<b>{fmt_money(s['long_term'])}</b> · net <b>{fmt_money(s['net_gain'])}</b></p>"
    )
    sells = [r | {"account": a} for a, rec in realized.items() for r in rec["rows"]]
    if sells:
        parts.append(
            table(
                ["Date", "Account", "Ticker", "Shares", "Proceeds", "Short-term", "Long-term"],
                [
                    [
                        f"{r['date']:%b %d}",
                        esc(r["account"]),
                        esc(r["ticker"]),
                        f"{r['units']:g}",
                        fmt_money(r["proceeds"]),
                        fmt_money(r["short_term"]),
                        fmt_money(r["long_term"]),
                    ]
                    for r in sells
                ],
            )
        )
    options = sum(rec.get("options") or 0.0 for rec in realized.values())
    if options:
        parts.append(
            f"<p>Includes {fmt_money(options)} net from option contracts closed this year "
            "(counted as short-term).</p>"
        )
    if s["basis_unknown_units"]:
        parts.append(
            f'<p style="font-size:13px;color:#6b7280">{s["basis_unknown_units"]:g} sold '
            "share(s) have no purchase on record (e.g. transferred in) — their gain isn't "
            "included.</p>"
        )
    return "".join(parts)


def _harvest_html(harvest: list[dict[str, Any]], s: dict[str, Any]) -> str:
    esc = html.escape
    parts = ["<h2>Losses you could harvest</h2>"]
    if not harvest:
        parts.append("<p>No taxable position is far enough below its cost to harvest.</p>")
        return "".join(parts)
    parts.append(
        f"<p>Selling these realizes <b>{fmt_money(-s['harvestable_loss'])}</b>: "
        f"{fmt_money(s['offsets_gains'])} offsets this year's gains, "
        f"{fmt_money(s['offsets_ordinary'])} offsets ordinary income (up to $3,000)"
        + (f", and {fmt_money(s['carry_forward'])} carries forward" if s["carry_forward"] else "")
        + f" — roughly {fmt_money(s['est_tax_saving'])} of tax.</p>"
    )
    parts.append(
        table(
            ["Ticker", "Account", "Loss", "Keep the exposure with", "Watch out"],
            [
                [
                    esc(c["ticker"]),
                    esc(c["account"]),
                    f"{fmt_money(c['loss_usd'])} ({c['loss_pct']:+.1f}%)",
                    esc(", ".join(c.get("swap_candidates") or []) or "—"),
                    esc(
                        f"bought within 30 days — sell after {c['wash_sale_until']}"
                        if c.get("wash_sale_until")
                        else f"don't rebuy before {c['rebuy_ok_after']}"
                    ),
                ]
                for c in harvest
            ],
        )
    )
    parts.append(
        '<p style="font-size:13px;color:#6b7280">Wash-sale rule: buying the same '
        "stock (in any account, IRA included, dividend reinvestment included) within 30 "
        "days before or after the sale disallows the loss. Turn off dividend "
        "reinvestment on a stock you plan to harvest.</p>"
    )
    return "".join(parts)


def _worthless_html(worthless: list[dict[str, Any]]) -> str:
    esc = html.escape
    total = sum(-r["loss_usd"] for r in worthless)
    parts = ["<h2>Possibly worthless — ask your preparer</h2>"]
    parts.append(
        f"<p><b>{fmt_money(total)}</b> of cost basis sits in holdings with no listing left. "
        "These never show up above because a loss can only be harvested by selling, and "
        "there is no bid to sell into.</p>"
    )
    parts.append(
        table(
            ["Holding", "Account", "Shares", "Cost basis", "Now worth", "Why"],
            [
                [
                    esc(r["symbol"]),
                    esc(r["account"]),
                    f"{r['units']:g}",
                    fmt_money(r["cost_basis_usd"]),
                    fmt_money(r["value_usd"]),
                    esc(r["reason"]),
                ]
                for r in worthless
            ],
        )
    )
    parts.append(
        '<p style="font-size:13px;color:#6b7280">A security that has become <i>wholly</i> '
        "worthless is treated as sold for $0 on the <b>last day of the tax year it became "
        "worthless</b> (IRC §165(g)) — which is usually an earlier year than this one, so "
        "the deduction may call for an amended return rather than anything done before "
        "December 31. Establishing that year, and that the security is worthless rather "
        "than merely unquoted, is your tax preparer's call, not this report's.</p>"
    )
    return "".join(parts)


def _wait_for_long_term_html(soon: list[dict[str, Any]]) -> str:
    esc = html.escape
    parts = ["<h2>Gains to leave alone for now</h2>"]
    if not soon:
        parts.append("<p>No short-term lot in profit turns long-term in the next 60 days.</p>")
        return "".join(parts)
    parts.append(
        table(
            ["Ticker", "Account", "Shares", "Gain", "Long-term from", "Tax saved by waiting"],
            [
                [
                    esc(r["ticker"]),
                    esc(r["account"]),
                    f"{r['units']:g}",
                    fmt_money(r["gain"]),
                    f"{r['long_term_on']:%b %d, %Y}",
                    f"~{fmt_money(r['tax_saved_by_waiting'])}",
                ]
                for r in soon
            ],
        )
    )
    return "".join(parts)
