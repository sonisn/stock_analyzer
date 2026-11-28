"""Small formatting pieces shared by the weekly email's sections: status
badges, the plain report table, money and percent."""

from __future__ import annotations

import html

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


def status_badge(label: str) -> str:
    fg, bg = _BADGE.get(label, ("#374151", "#f3f4f6"))
    return (
        f'<span style="display:inline-block;padding:1px 8px;border-radius:999px;'
        f'font-size:11px;font-weight:600;color:{fg};background:{bg}">{html.escape(label)}</span>'
    )


def table(header: list[str], rows: list[list[str]]) -> str:
    head = "".join(f'<th style="width:auto">{html.escape(h)}</th>' for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="health"><tr>{head}</tr>{body}</table>'


def fmt_money(v: float) -> str:
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v:+.1f}%"
