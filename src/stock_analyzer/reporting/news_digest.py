"""The evening news watch, grouped by stock and ranked by priority.

Since every holding joined the news watch (EVENT_WATCH_HOLDINGS), an
evening carries 50-80 events across a dozen companies; emailed as one flat
list in feed order, the FCC ruling sat between a school lease and a
Thanksgiving launch date. This module orders them, deterministically and
without another model call:

  * each event gets a priority score from what the reader model already
    said about it — its kind (a regulator's decision or results outrank a
    financing; "other" is last), its direction (bad news first: it is the
    one that can break a thesis), how many outlets carried it, and whether
    the source is a wire, a major paper or an agency;
  * near-identical headlines the model did not group are merged (the same
    story from two outlets on different evenings' feeds);
  * events are grouped per stock, and stocks ordered by their most
    important event, then how much news they had, then position size.

`render_news` turns the groups into the email's news section: one
"at a glance" line per stock, then a card per stock with its high and
medium items in full and the rest condensed to a line each.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

KIND_WEIGHT = {
    "regulatory": 5,
    "legal": 5,
    "results": 5,
    "customer": 4,
    "contract": 4,
    "management": 4,
    "partnership": 3,
    "milestone": 3,
    "financing": 2,
    "other": 1,
}
DIRECTION_WEIGHT = {"negative": 2, "mixed": 1, "positive": 0}
HIGH, MEDIUM = 7, 4  # score thresholds for the priority labels

# Wires, major papers and agencies: a story from one of these is more
# likely to be the event itself than a rewrite of it.
_TOP_SOURCES = re.compile(
    r"\b(reuters|bloomberg|wall street journal|wsj|financial times|new york times|"
    r"cnbc|associated press|ap news|business wire|pr newswire|globenewswire|"
    r"barron'?s|the information|nikkei|axios|washington post|politico|"
    r"\.gov|sec\.gov|federal register)\b",
    re.IGNORECASE,
)

_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "its", "after", "over",
    "into", "amid", "says", "said", "will", "has", "have", "are", "was", "new",
}  # fmt: skip


def source_bonus(source: str) -> int:
    return 1 if _TOP_SOURCES.search(source or "") else 0


def score_event(event: dict[str, Any]) -> int:
    """Higher = read first. Kind 1-5, +2 bad news / +1 mixed, +1 per extra
    outlet (up to 3), +1 for a wire, major paper or agency."""
    return (
        KIND_WEIGHT.get(event.get("kind") or "other", 1)
        + DIRECTION_WEIGHT.get(event.get("direction") or "", 0)
        + min(len(event.get("also") or []), 3)
        + source_bonus(event.get("source") or "")
    )


def priority(score: int) -> str:
    return "high" if score >= HIGH else "medium" if score >= MEDIUM else "low"


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def similar(a: str, b: str, *, threshold: float = 0.6) -> bool:
    """Two headlines about the same story: most of their words shared."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= threshold


def merge_near_duplicates(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One stock's events with near-identical headlines folded into the
    higher-scored one's `also`. Returned best first."""
    kept: list[dict[str, Any]] = []
    for e in sorted(events, key=score_event, reverse=True):
        twin = next((k for k in kept if similar(k.get("title") or "", e.get("title") or "")), None)
        if twin is None:
            kept.append({**e, "also": list(e.get("also") or [])})
        else:
            twin["also"] += [e, *(e.get("also") or [])]
    return kept


@dataclass
class StockNews:
    ticker: str
    events: list[dict[str, Any]] = field(default_factory=list)  # best first, each with "score"
    weight_pct: float | None = None  # share of the portfolio
    day_pct: float | None = None  # today's move

    @property
    def top_score(self) -> int:
        return self.events[0]["score"] if self.events else 0

    def count(self, direction: str) -> int:
        return sum(1 for e in self.events if e.get("direction") == direction)

    def by_priority(self, level: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["priority"] == level]


def group_by_stock(
    events: list[dict[str, Any]],
    *,
    weights: dict[str, float] | None = None,
    day_moves: dict[str, float] | None = None,
) -> list[StockNews]:
    """Events grouped per ticker, each group sorted by score, and groups
    ordered by top score, then the sum of their three best, then weight."""
    weights, day_moves = weights or {}, day_moves or {}
    per: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        per.setdefault(e["ticker"], []).append(e)
    groups = []
    for ticker, evs in per.items():
        merged = []
        for e in merge_near_duplicates(evs):
            s = score_event(e)
            merged.append({**e, "score": s, "priority": priority(s)})
        merged.sort(key=lambda e: e["score"], reverse=True)
        groups.append(StockNews(ticker, merged, weights.get(ticker), day_moves.get(ticker)))
    groups.sort(
        key=lambda g: (
            g.top_score,
            sum(e["score"] for e in g.events[:3]),
            g.weight_pct or 0.0,
        ),
        reverse=True,
    )
    return groups


def subject_news(groups: list[StockNews], *, names: int = 3) -> str:
    """The subject's news part: the top stocks by priority and a count,
    e.g. "news: NVDA regulatory, TSLA legal +7 more"."""
    if not groups:
        return ""
    total = sum(len(g.events) for g in groups)
    lead = [f"{g.ticker} {g.events[0]['kind']}" for g in groups[:names]]
    rest = total - len(lead)
    return "news: " + ", ".join(lead) + (f" +{rest} more" if rest > 0 else "")


# --- the email -----------------------------------------------------------------

INK, MUTED, LINE, CARD = "#111827", "#6b7280", "#e5e7eb", "#ffffff"
DIRECTION = {
    "positive": ("▲", "#15803d"),
    "negative": ("▼", "#b91c1c"),
    "mixed": ("◆", "#b45309"),
}
PRIORITY_STYLE = {
    "high": ("#4338ca", "#eef2ff"),
    "medium": ("#0369a1", "#f0f9ff"),
    "low": ("#6b7280", "#f9fafb"),
}


def _e(x: Any) -> str:
    return html.escape(str(x or ""))


def pill(text: str, fg: str, bg: str) -> str:
    return (
        f"<span style='display:inline-block;padding:1px 8px;border-radius:999px;"
        f"font-size:11px;font-weight:600;letter-spacing:.02em;color:{fg};"
        f"background:{bg}'>{_e(text)}</span>"
    )


def _arrow(direction: str) -> str:
    sym, color = DIRECTION.get(direction or "", ("•", MUTED))
    return f"<span style='color:{color};font-weight:700'>{sym}</span>"


def _pct(x: float | None) -> str:
    if x is None:
        return ""
    color = "#15803d" if x > 0 else "#b91c1c" if x < 0 else MUTED
    return f"<span style='color:{color};font-weight:600'>{x:+.1f}%</span>"


def _event_full(e: dict[str, Any]) -> str:
    fg, bg = PRIORITY_STYLE[e["priority"]]
    also = e.get("also") or []
    rows = [
        f"<div style='margin-bottom:4px'>{_arrow(e.get('direction') or '')} "
        f"{pill(e['kind'], fg, bg)} "
        f"<b style='color:{INK}'>{_e(e.get('what') or e.get('title'))}</b></div>",
    ]
    if e.get("why"):
        rows.append(
            f"<div style='color:#374151;font-size:13px;margin-bottom:4px'>"
            f"<i>Why it could matter:</i> {_e(e['why'])}</div>"
        )
    rows.append(
        f"<div style='font-size:12px;color:{MUTED}'>"
        f"<a href='{_e(e.get('url'))}' style='color:#2563eb;text-decoration:none'>"
        f"{_e(e.get('title'))}</a> · {_e(e.get('source'))}, {_e(e.get('published'))}"
        + (
            " · also "
            + ", ".join(
                f"<a href='{_e(a.get('url'))}' style='color:{MUTED}'>{_e(a.get('source'))}</a>"
                for a in also
            )
            if also
            else ""
        )
        + "</div>"
    )
    return (
        f"<div style='padding:10px 12px;margin:8px 0;border-left:3px solid {fg};"
        f"background:{bg};border-radius:6px'>" + "".join(rows) + "</div>"
    )


def _event_line(e: dict[str, Any]) -> str:
    return (
        f"<li style='margin:3px 0'>{_arrow(e.get('direction') or '')} "
        f"<span style='color:{MUTED}'>{_e(e['kind'])}:</span> "
        f"<a href='{_e(e.get('url'))}' style='color:#374151;text-decoration:none'>"
        f"{_e(e.get('what') or e.get('title'))}</a> "
        f"<span style='color:{MUTED};font-size:11px'>({_e(e.get('source'))})</span></li>"
    )


def stock_card(g: StockNews) -> str:
    meta = []
    if g.day_pct is not None:
        meta.append(f"today {_pct(g.day_pct)}")
    if g.weight_pct is not None:
        meta.append(f"{g.weight_pct:.1f}% of portfolio")
    tally = " ".join(
        f"{_arrow(d)} {n}" for d in ("negative", "mixed", "positive") if (n := g.count(d))
    )
    head = (
        "<table role='presentation' width='100%' cellpadding='0' cellspacing='0'><tr>"
        f"<td style='font-size:17px;font-weight:700;color:{INK}'>{_e(g.ticker)} "
        f"<span style='font-size:12px;font-weight:400;color:{MUTED}'>"
        f"{' · '.join(meta)}</span></td>"
        f"<td align='right' style='font-size:12px;color:{MUTED};white-space:nowrap'>"
        f"{tally}</td></tr></table>"
    )
    full = [_event_full(e) for e in g.events if e["priority"] != "low"]
    low = g.by_priority("low")
    minor = (
        f"<div style='font-size:12px;color:{MUTED};margin-top:8px'>"
        f"{'Also' if full else 'Minor'} ({len(low)}):</div>"
        f"<ul style='margin:2px 0 0 0;padding-left:18px;font-size:13px'>"
        + "".join(_event_line(e) for e in low)
        + "</ul>"
        if low
        else ""
    )
    return card(head + "".join(full) + minor)


def card(inner: str) -> str:
    return (
        f"<div style='background:{CARD};border:1px solid {LINE};border-radius:10px;"
        f"padding:14px 16px;margin:12px 0'>{inner}</div>"
    )


def at_a_glance(groups: list[StockNews]) -> str:
    """One line per stock: its most important event and how much else."""
    rows = []
    for g in groups:
        top = g.events[0]
        fg, bg = PRIORITY_STYLE[top["priority"]]
        more = len(g.events) - 1
        rows.append(
            f"<tr><td style='padding:5px 8px 5px 0;font-weight:700;color:{INK};"
            f"white-space:nowrap;vertical-align:top'>{_e(g.ticker)}</td>"
            f"<td style='padding:5px 8px 5px 0;vertical-align:top;white-space:nowrap'>"
            f"{pill(top['priority'], fg, bg)}</td>"
            f"<td style='padding:5px 0;color:#374151;font-size:13px'>"
            f"{_arrow(top.get('direction') or '')} {_e(top.get('what') or top.get('title'))}"
            + (f" <span style='color:{MUTED}'>+{more} more</span>" if more else "")
            + "</td></tr>"
        )
    return (
        "<table role='presentation' width='100%' cellpadding='0' cellspacing='0' "
        "style='border-collapse:collapse'>" + "".join(rows) + "</table>"
    )


def summary_line(groups: list[StockNews]) -> str:
    events = [e for g in groups for e in g.events]
    high = sum(1 for e in events if e["priority"] == "high")
    neg = sum(1 for e in events if e.get("direction") == "negative")
    return (
        f"{len(events)} news item{'s' if len(events) != 1 else ''} across "
        f"{len(groups)} holding{'s' if len(groups) != 1 else ''} · {high} high priority · "
        f"{neg} negative"
    )


def render_news(groups: list[StockNews]) -> str:
    """The email's news section: at a glance, then a card per stock."""
    if not groups:
        return ""
    return (
        section_title("Company news", summary_line(groups))
        + card(at_a_glance(groups))
        + "".join(stock_card(g) for g in groups)
        + f"<p style='font-size:12px;color:{MUTED}'><i>From headlines, read by an open "
        "model and ranked by type, direction and coverage: open the link before acting "
        "on one.</i></p>"
    )


def section_title(title: str, sub: str = "") -> str:
    return (
        f"<h2 style='font-size:15px;text-transform:uppercase;letter-spacing:.06em;"
        f"color:{MUTED};margin:28px 0 2px 0'>{_e(title)}</h2>"
        + (f"<div style='font-size:13px;color:{MUTED};margin-bottom:4px'>{_e(sub)}</div>"
           if sub else "")
    )  # fmt: skip


__all__ = [
    "StockNews",
    "card",
    "group_by_stock",
    "merge_near_duplicates",
    "priority",
    "render_news",
    "score_event",
    "section_title",
    "similar",
    "subject_news",
]
