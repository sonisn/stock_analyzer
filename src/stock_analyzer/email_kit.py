"""Shared building blocks for every HTML email: the page shell, its header,
cards, pills and section titles, in one palette.

Email clients ignore most of a page's <head>: Gmail keeps a <style> block
but drops <body> styles, and Outlook understands tables better than flex.
So the shell's look is inline styles on a wrapper <div>, layout that must
sit side by side is a table, and `css` (class rules for a long report like
the weekly email) rides along in <style> for the clients that keep it.

The discover/rebalance report (discover/reports/report_html.py) uses the
shell too, with its own class rules for charts and cards; plain-text emails
(the job failure alert) stay plain text; the model review is HTML around
monospace blocks.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from datetime import date
from typing import Any

INK, MUTED, LINE, CARD, BACKDROP = "#111827", "#6b7280", "#e5e7eb", "#ffffff", "#f3f4f6"
LINK = "#2563eb"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
# (text, background) pairs for pills
RED, AMBER, GREEN = ("#b91c1c", "#fef2f2"), ("#b45309", "#fffbeb"), ("#15803d", "#f0fdf4")
BLUE, INDIGO, GREY = ("#0369a1", "#f0f9ff"), ("#4338ca", "#eef2ff"), ("#6b7280", "#f9fafb")


def esc(x: Any) -> str:
    return html.escape(str(x if x is not None else ""))


def pill(text: str, fg: str, bg: str) -> str:
    return (
        f"<span style='display:inline-block;padding:1px 8px;border-radius:999px;"
        f"font-size:11px;font-weight:600;letter-spacing:.02em;color:{fg};"
        f"background:{bg}'>{esc(text)}</span>"
    )


def card(inner: str, *, accent: str | None = None) -> str:
    """A white panel; `accent` colours its left edge."""
    edge = f"border-left:4px solid {accent};" if accent else ""
    return (
        f"<div style='background:{CARD};border:1px solid {LINE};{edge}border-radius:10px;"
        f"padding:14px 16px;margin:12px 0'>{inner}</div>"
    )


def section_title(title: str, sub: str = "") -> str:
    return (
        f"<h2 style='font-size:15px;text-transform:uppercase;letter-spacing:.06em;"
        f"color:{MUTED};margin:28px 0 2px 0;border:0;padding:0'>{esc(title)}</h2>"
        + (f"<div style='font-size:13px;color:{MUTED};margin-bottom:4px'>{esc(sub)}</div>"
           if sub else "")
    )  # fmt: skip


def note(text_html: str) -> str:
    """Small grey italic print under a section (already-escaped HTML)."""
    return f"<p style='font-size:12px;color:{MUTED}'><i>{text_html}</i></p>"


def signed_pct(x: float | None, digits: int = 1) -> str:
    """+1.2% in green, -1.2% in red, '' for None."""
    if x is None:
        return ""
    color = GREEN[0] if x > 0 else RED[0] if x < 0 else MUTED
    return f"<span style='color:{color};font-weight:600'>{x:+.{digits}f}%</span>"


def header(
    title: str, *, kicker: str = "", chips: Sequence[str] = (), day: date | None = None
) -> str:
    when = f"{day:%A, %B} {day.day}" if day else ""
    top = " · ".join(x for x in (kicker, when) if x)
    return (
        "<div style='padding:18px 4px 6px 4px'>"
        + (
            f"<div style='font-size:12px;color:{MUTED};text-transform:uppercase;"
            f"letter-spacing:.08em'>{esc(top)}</div>"
            if top
            else ""
        )
        + f"<div style='font-size:22px;font-weight:700;color:{INK};margin:4px 0 10px 0'>"
        f"{esc(title)}</div>" + (f"<div>{' '.join(chips)}</div>" if chips else "") + "</div>"
    )


def page(
    title: str,
    body: str,
    *,
    kicker: str = "",
    chips: Sequence[str] = (),
    day: date | None = None,
    css: str = "",
    boxed: bool = True,
    max_width: int = 720,
) -> str:
    """A whole email. `boxed` puts the body on one white panel (a report);
    unboxed, the body's own cards sit on the grey backdrop (an alert)."""
    content = (
        f"<div style='background:{CARD};border:1px solid {LINE};border-radius:12px;"
        f"padding:6px 20px 20px'>{body}</div>"
        if boxed
        else body
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title)}</title>"
        + (f"<style>{css}</style>" if css else "")
        + f"</head><body style='margin:0;padding:0;background:{BACKDROP}'>"
        f'<div style="font-family:{FONT};max-width:{max_width}px;margin:0 auto;'
        f"padding:8px 14px 28px;color:{INK};font-size:14px;line-height:1.5;"
        f'background:{BACKDROP}">'
        + header(title, kicker=kicker, chips=chips, day=day)
        + content
        + "</div></body></html>"
    )


__all__ = [
    "AMBER",
    "BLUE",
    "GREEN",
    "GREY",
    "INDIGO",
    "INK",
    "LINE",
    "LINK",
    "MUTED",
    "RED",
    "card",
    "esc",
    "header",
    "note",
    "page",
    "pill",
    "section_title",
    "signed_pct",
]
