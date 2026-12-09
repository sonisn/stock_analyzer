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
    story from two outlets on different evenings' feeds), and so are a
    stock's events the model gave the same story label;
  * an update on a story already emailed on an earlier evening (the
    merger talks, the CEO probe) is condensed to one line, unless the model
    rated what is new in it a 5;
  * events are grouped per stock, and stocks ordered by their most
    important event, then how much news they had, then position size.

`render_news` turns the groups into the email's news section: one
"at a glance" line per stock, then a card per stock with its high and
medium items in full and the rest condensed to a line each.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..email_kit import (
    AMBER,
    BLUE,
    GREEN,
    GREY,
    INDIGO,
    INK,
    LINK,
    MUTED,
    RED,
    card,
    esc,
    pill,
    section_title,
    signed_pct,
)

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
FULL_UPDATE = 5  # an update on an emailed story is shown in full only at this materiality
UPDATE_PENALTY = 3  # condensed updates sort after the night's new stories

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
    outlet (up to 3), +1 for a wire, major paper or agency, and the model's
    materiality (1-5) as -2..+2 around its middle when it gave one."""
    materiality = event.get("materiality")
    return (
        (int(materiality) - 3 if materiality else 0)
        + KIND_WEIGHT.get(event.get("kind") or "other", 1)
        + DIRECTION_WEIGHT.get(event.get("direction") or "", 0)
        + min(len(event.get("also") or []), 3)
        + source_bonus(event.get("source") or "")
    )


def priority(score: int) -> str:
    return "high" if score >= HIGH else "medium" if score >= MEDIUM else "low"


def condensed_update(event: dict[str, Any]) -> bool:
    """An update on a story already emailed, with nothing decisive in it."""
    return bool(event.get("update")) and int(event.get("materiality") or 0) < FULL_UPDATE


def _same_story(a: dict[str, Any], b: dict[str, Any]) -> bool:
    sa = re.sub(r"[^a-z0-9]+", " ", (a.get("story") or "").lower()).strip()
    sb = re.sub(r"[^a-z0-9]+", " ", (b.get("story") or "").lower()).strip()
    return bool(sa) and sa == sb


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
        twin = next(
            (
                k
                for k in kept
                if similar(k.get("title") or "", e.get("title") or "") or _same_story(k, e)
            ),
            None,
        )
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

    @property
    def has_new(self) -> bool:
        """Some event is not a condensed update on an emailed story."""
        return any(not e.get("condensed") for e in self.events)


def group_by_stock(
    events: list[dict[str, Any]],
    *,
    weights: dict[str, float] | None = None,
    day_moves: dict[str, float] | None = None,
) -> list[StockNews]:
    """Events grouped per ticker, each group sorted by score with condensed
    updates last, and groups ordered new stories first, then by top score,
    the sum of their three best, and weight."""
    weights, day_moves = weights or {}, day_moves or {}
    per: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        per.setdefault(e["ticker"], []).append(e)
    groups = []
    for ticker, evs in per.items():
        merged = []
        for e in merge_near_duplicates(evs):
            s = score_event(e)
            if condensed_update(e):
                merged.append(
                    {**e, "score": s - UPDATE_PENALTY, "priority": "low", "condensed": True}
                )
            else:
                merged.append({**e, "score": s, "priority": priority(s), "condensed": False})
        merged.sort(
            key=lambda e: (e["priority"] != "low", not e["condensed"], e["score"]), reverse=True
        )
        groups.append(StockNews(ticker, merged, weights.get(ticker), day_moves.get(ticker)))
    # A stock with only updates on stories already emailed goes last, below
    # one with a minor new story: on Dec 1-4, and in a preview of Dec 7's
    # email, the Nvidia probe's daily follow-ups (a negative legal story in
    # many outlets) out-scored every new story and led the email and its
    # subject.
    groups.sort(
        key=lambda g: (
            g.has_new,
            g.top_score,
            sum(e["score"] for e in g.events[:3]),
            g.weight_pct or 0.0,
        ),
        reverse=True,
    )
    return groups


def only_updates(events: list[dict[str, Any]]) -> bool:
    """Every event is an update on a story already emailed that the email
    would condense: not news enough to send an email on its own."""
    return bool(events) and all(condensed_update(e) for e in events)


def subject_news(groups: list[StockNews], *, names: int = 3) -> str:
    """The subject's news part: the top stocks by priority and a count,
    e.g. "news: NVDA regulatory, TSLA legal +7 more"."""
    if not groups:
        return ""
    total = sum(len(g.events) for g in groups)
    # Only new stories are named: an update on an emailed one leading the
    # subject reads as the same news again ("NVDA legal" five evenings running).
    lead = [f"{g.ticker} {g.events[0]['kind']}" for g in groups if g.has_new][:names]
    if not lead:
        return f"news: {total} update{'s' * (total > 1)} on earlier stories"
    rest = total - len(lead)
    return "news: " + ", ".join(lead) + (f" +{rest} more" if rest > 0 else "")


# --- the email -----------------------------------------------------------------

DIRECTION = {
    "positive": ("▲", GREEN[0]),
    "negative": ("▼", RED[0]),
    "mixed": ("◆", AMBER[0]),
}
PRIORITY_STYLE = {"high": INDIGO, "medium": BLUE, "low": GREY}


def _arrow(direction: str) -> str:
    sym, color = DIRECTION.get(direction or "", ("•", MUTED))
    return f"<span style='color:{color};font-weight:700'>{sym}</span>"


def _event_full(e: dict[str, Any]) -> str:
    fg, bg = PRIORITY_STYLE[e["priority"]]
    also = e.get("also") or []
    rows = [
        f"<div style='margin-bottom:4px'>{_arrow(e.get('direction') or '')} "
        f"{pill(e['kind'], fg, bg)} "
        f"<b style='color:{INK}'>{esc(e.get('what') or e.get('title'))}</b></div>",
    ]
    if e.get("why"):
        rows.append(
            f"<div style='color:#374151;font-size:13px;margin-bottom:4px'>"
            f"<i>Why it could matter:</i> {esc(e['why'])}</div>"
        )
    rows.append(
        f"<div style='font-size:12px;color:{MUTED}'>"
        f"<a href='{esc(e.get('url'))}' style='color:{LINK};text-decoration:none'>"
        f"{esc(e.get('title'))}</a> · {esc(e.get('source'))}, {esc(e.get('published'))}"
        + (
            " · also "
            + ", ".join(
                f"<a href='{esc(a.get('url'))}' style='color:{MUTED}'>{esc(a.get('source'))}</a>"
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
    label = f"update · {e['story']}" if e.get("update") and e.get("story") else e["kind"]
    return (
        f"<li style='margin:3px 0'>{_arrow(e.get('direction') or '')} "
        f"<span style='color:{MUTED}'>{esc(label)}:</span> "
        f"<a href='{esc(e.get('url'))}' style='color:#374151;text-decoration:none'>"
        f"{esc(e.get('what') or e.get('title'))}</a> "
        f"<span style='color:{MUTED};font-size:11px'>({esc(e.get('source'))})</span></li>"
    )


def stock_card(g: StockNews) -> str:
    meta = []
    if g.day_pct is not None:
        meta.append(f"today {signed_pct(g.day_pct)}")
    if g.weight_pct is not None:
        meta.append(f"{g.weight_pct:.1f}% of portfolio")
    tally = " ".join(
        f"{_arrow(d)} {n}" for d in ("negative", "mixed", "positive") if (n := g.count(d))
    )
    head = (
        "<table role='presentation' width='100%' cellpadding='0' cellspacing='0'><tr>"
        f"<td style='font-size:17px;font-weight:700;color:{INK}'>{esc(g.ticker)} "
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


def at_a_glance(groups: list[StockNews]) -> str:
    """One line per stock: its most important event and how much else."""
    rows = []
    for g in groups:
        top = g.events[0]
        fg, bg = PRIORITY_STYLE[top["priority"]]
        more = len(g.events) - 1
        rows.append(
            f"<tr><td style='padding:5px 8px 5px 0;font-weight:700;color:{INK};"
            f"white-space:nowrap;vertical-align:top'>{esc(g.ticker)}</td>"
            f"<td style='padding:5px 8px 5px 0;vertical-align:top;white-space:nowrap'>"
            f"{pill(top['priority'], fg, bg)}</td>"
            f"<td style='padding:5px 0;color:#374151;font-size:13px'>"
            f"{_arrow(top.get('direction') or '')} {esc(top.get('what') or top.get('title'))}"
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


__all__ = [
    "StockNews",
    "condensed_update",
    "group_by_stock",
    "merge_near_duplicates",
    "priority",
    "render_news",
    "score_event",
    "similar",
    "subject_news",
]
