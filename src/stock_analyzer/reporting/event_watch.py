"""Company events for the watched stocks (EVENT_WATCH_TICKERS), in the
evening holding alert: a new customer, an approval, a contract, a denial.

Each evening (cli/evening.holding_alerts) for every watched ticker:
  1. the last few days of Google News headlines naming the company that
     look like an event (data/event_news.looks_like_event);
  2. the ones not seen before are read in ONE call on the bulk open model
     (OPENROUTER_NEWS_MODEL, GLM-5.3-Flash, ~$0.0005), which keeps only
     those that report something happening to the company — not a sector
     move, a price move or commentary — groups repeats of the same event,
     and says in a line what happened and why it could matter;
  3. every headline read is stored in `watch_news`, so none is read or
     emailed twice.

Headlines only: Google News links are redirects, and a line from the
headline is enough to decide whether to open it. The model is told to
report only what a headline says.
"""

from __future__ import annotations

import hashlib
import html
import re
from datetime import date, timedelta
from typing import Any

from sqlmodel import select

from ..agents.filing_reader import READER_EXTRA
from ..data.event_news import company_query, fetch_events
from ..db.session import get_session
from ..db.tables import WatchNews
from ..logging import get_logger
from ..openrouter import OpenRouter, parse_json_object
from ..usage import BudgetExceededError
from .news_digest import similar

logger = get_logger(__name__)

MAX_TOKENS = 4_000
REPEAT_DAYS = 7  # an event emailed this recently is not news again
REPEAT_SIMILARITY = 0.5  # share of headline words in common
# Events the model rates below this (1-5) are stored as read but not emailed:
# of 770 headlines read Nov 18-27, 220 distinct events were kept, ~25 an
# evening, many of them minor (a school lease, a launch date).
MIN_MATERIALITY = 3
KINDS = (
    "customer",
    "regulatory",
    "contract",
    "partnership",
    "milestone",
    "financing",
    "legal",
    "management",
    "results",
    "other",
)

INSTRUCTIONS = f"""\
You screen news headlines about one company for a long-term (3-5 year)
shareholder. You see headlines only. Report only what a headline itself
says; never add facts, numbers or names it does not contain.

Keep a headline only when it reports something that HAPPENED TO OR WAS
DONE BY THIS company: a customer or order, a regulator's or agency's
decision, a contract, a partnership, a project milestone, a financing or
share sale, a lawsuit, a management change, results. Drop: price moves,
sector moves driven by other companies, analyst ratings and targets,
rankings, predictions and opinion pieces.

Several headlines about the same event are one event: keep the clearest,
list the others in "same_as".

Return ONE JSON object, no prose:
{{"events": [{{"i": <headline number>, "same_as": [<numbers>],
  "kind": "{"|".join(KINDS)}",
  "direction": "positive|negative|mixed",
  "materiality": <1-5>,
  "story": "<=5 words naming the story, e.g. Tesla-SpaceX merger",
  "update": <true when it continues a story under "Already reported">,
  "what": "<=25 words: what happened, from the headline",
  "why": "<=30 words: why it could matter to the business over years"}}]}}
Materiality, for a 3-5 year holder: 5 could change the long-term case
(a major customer won or lost, a regulator's decisive ruling, results that
reset expectations, a CEO change); 4 is a clear step for the business; 3 is
worth knowing; 2 is minor (a small local deal, a routine launch, a school
lease); 1 is trivia. Events below 3 are not shown, so rate honestly.

Drop a headline that reports the same event as one listed under "Already
reported" (another outlet, new wording, a follow-up with no new fact), or
that recaps an event from before the last few days (an earlier quarter's
results, an old deal resurfacing in a new article).

A headline with a genuinely new fact on a story already reported (a merger
price agreed, a probe turned into charges) is kept with "update": true and
that story's label copied exactly into "story". Rate an update's
materiality by what is new in it, not by the story as a whole.

Return {{"events": []}} when nothing qualifies."""


def _key(ticker: str, title: str) -> str:
    norm = re.sub(r"\W+", " ", title.lower()).strip()
    return hashlib.sha1(f"{ticker}|{norm}".encode()).hexdigest()


def _seen(db: str, keys: list[str]) -> set[str]:
    if not keys:
        return set()
    with get_session(db) as session:
        rows = session.exec(
            select(WatchNews.key).where(WatchNews.key.in_(keys))  # ty: ignore[unresolved-attribute]
        ).all()
    return set(rows)


def read_headlines(
    client: OpenRouter,
    ticker: str,
    name: str,
    items: list[dict[str, Any]],
    *,
    model: str,
    recent: list[dict[str, str]] | None = None,
    today: date | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """(events kept, cost). Each event is its headline item plus kind,
    direction, what, why and the repeats (`also`). `recent` are the events
    already emailed for this company (recent_events), shown to the model so
    a reworded repeat is dropped."""
    lines = [
        f"{n}. [{i['published'] or '?'}] {i['source']}: {i['title']}"
        for n, i in enumerate(items, 1)
    ]
    prompt = f"Company: {name} ({ticker})\n"
    if today is not None:
        prompt += f"Today: {today.isoformat()}\n"
    if recent:
        prompt += "\nAlready reported (do not repeat):\n" + "\n".join(
            f"- [{r['published'] or '?'}]"
            + (f" ({r['story']})" if r.get("story") else "")
            + f" {r['what'] or r['title']}"
            for r in recent
        )
        prompt += "\n"
    prompt += "\nHeadlines:\n" + "\n".join(lines)
    reply = client.complete(
        "EventWatch", model, INSTRUCTIONS, prompt, max_tokens=MAX_TOKENS, extra=READER_EXTRA
    )
    parsed = parse_json_object(reply.text)
    if parsed is None or not isinstance(parsed.get("events"), list):
        # An empty or cut-off reply (a thinking model can spend its whole
        # output on reasoning) is not "no events": raising keeps the
        # headlines unstored, so tomorrow's run reads them again.
        raise ValueError(f"unreadable reply on {model}: {reply.text[:80]!r}")
    out: list[dict[str, Any]] = []
    for e in parsed.get("events") or []:
        if not isinstance(e, dict):
            continue
        try:
            n = int(e.get("i"))
        except TypeError, ValueError:
            continue
        if not 1 <= n <= len(items):
            continue
        also = []
        for m in e.get("same_as") or []:
            try:
                m = int(m)
            except TypeError, ValueError:
                continue
            if 1 <= m <= len(items) and m != n:
                also.append(items[m - 1])
        out.append(
            {
                **items[n - 1],
                "ticker": ticker,
                "kind": e.get("kind") if e.get("kind") in KINDS else "other",
                "direction": e.get("direction") or "",
                "what": str(e.get("what") or "")[:300],
                "why": str(e.get("why") or "")[:300],
                "materiality": _materiality(e.get("materiality")),
                "story": str(e.get("story") or "")[:80],
                "update": _is_update(e, recent or []),
                "also": also,
            }
        )
    kept = [e for e in out if e["materiality"] >= MIN_MATERIALITY]
    if len(kept) < len(out):
        logger.info("Event watch %s: %d minor event(s) not shown", ticker, len(out) - len(kept))
    return kept, reply.cost_usd


def _story_key(story: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", story.lower()).strip()


def _is_update(e: dict[str, Any], recent: list[dict[str, str]]) -> bool:
    """The model's "update" flag, or its story label matching one already
    reported (a model that copies the label but forgets the flag)."""
    if e.get("update") is True:
        return True
    key = _story_key(str(e.get("story") or ""))
    return bool(key) and any(_story_key(r.get("story") or "") == key for r in recent)


def _materiality(v: Any) -> int:
    """1-5; a missing or unreadable rating counts as the bar itself, so a
    model that leaves it out never silences the watch."""
    try:
        return min(5, max(1, int(v)))
    except TypeError, ValueError:
        return MIN_MATERIALITY


def kept_events(db: str, *, today: date, days: int = REPEAT_DAYS) -> list[dict[str, str]]:
    """Every company's events kept on the evenings of the last `days` days
    (not today)."""
    since = (today - timedelta(days=days)).isoformat()
    with get_session(db) as session:
        rows = session.exec(
            select(WatchNews).where(
                WatchNews.event == True,  # noqa: E712
                WatchNews.kind != "",
                WatchNews.read_on >= since,
                WatchNews.read_on < today.isoformat(),
            )
        ).all()
        return [
            {
                "ticker": r.ticker,
                "published": r.published,
                "title": r.title,
                "what": r.what,
                "story": r.story,
            }
            for r in rows
        ]


def about(events: list[dict[str, str]], ticker: str, name: str) -> list[dict[str, str]]:
    """The events filed under `ticker`, and those under another stock that
    name this company: the Tesla-SpaceX merger reported under SPCX is
    already reported for TSLA."""
    short = company_query(name).strip('"').lower()
    word = re.compile(rf"\b{re.escape(short)}\b") if short else None
    tick = re.compile(rf"\b{re.escape(ticker)}\b")

    def names_it(e: dict[str, str]) -> bool:
        text = f"{e.get('title') or ''} {e.get('what') or ''}"
        return bool(tick.search(text) or (word and word.search(text.lower())))

    return [e for e in events if e.get("ticker") == ticker or names_it(e)]


def recent_events(
    db: str, ticker: str, *, today: date, days: int = REPEAT_DAYS, name: str = ""
) -> list[dict]:
    """The events already emailed about `ticker` in the last `days` days:
    what a new headline must not repeat."""
    return about(kept_events(db, today=today, days=days), ticker, name or ticker)


def last_run_day(db: str, *, today: date) -> date | None:
    """The last evening before today the watch read anything."""
    with get_session(db) as session:
        row = session.exec(
            select(WatchNews.read_on)
            .where(WatchNews.read_on < today.isoformat())
            .order_by(WatchNews.read_on.desc())  # ty: ignore[unresolved-attribute]
            .limit(1)
        ).first()
    return date.fromisoformat(row) if row else None


def is_repeat(item: dict[str, Any], recent: list[dict[str, str]]) -> bool:
    """A headline whose words mostly match an event already emailed."""
    title = item.get("title") or ""
    return any(
        similar(title, r["title"], threshold=REPEAT_SIMILARITY)
        or similar(title, r["what"], threshold=REPEAT_SIMILARITY)
        for r in recent
    )


def new_watch_events(
    client: OpenRouter,
    db: str,
    names: dict[str, str],
    *,
    today: date,
    model: str,
) -> list[dict[str, Any]]:
    """The watched companies' new events. `names` maps ticker -> company
    name. Stops quietly at the OpenRouter cap; one failing ticker never
    stops the others.

    Three guards against the same news on consecutive evenings, beyond the
    exact-headline key: a headline published before the last evening run
    was already in that run's feed, so it is not new (Monday reaches back
    to Friday); one whose words match an event emailed in the last
    REPEAT_DAYS is dropped without a model call; and the model sees those
    events, to drop a reworded repeat ("US authorizes SpaceX…" on the 25th,
    "FCC conditionally approves SpaceX…" on the 27th).

    "Earlier events" are every stock's that name this company, plus those
    already found tonight under another stock: the Tesla-SpaceX merger,
    Bloom's SpaceX order and Nvidia's SpaceX platform each went out under
    two stocks (Nov 30-Dec 4). And the model labels each event's story and
    flags an update on one already reported, which the email condenses
    (news_digest.condensed_update): the merger talks and the Nvidia CEO
    probe brought a reworded follow-up every evening."""
    found: list[dict[str, Any]] = []
    last = last_run_day(db, today=today)
    earlier = kept_events(db, today=today)
    for ticker, name in names.items():
        items = fetch_events(name, today=today)
        if last is not None:
            items = [i for i in items if i["published"] is None or i["published"] >= last]
        keys = {_key(ticker, i["title"]): i for i in items}
        seen = _seen(db, list(keys))
        fresh = [i for k, i in keys.items() if k not in seen]
        if not fresh:
            continue
        # Earlier evenings' events about this company, and tonight's so far
        # under any stock: the same story is sent once, under one stock.
        recent = about(earlier, ticker, name)
        tonight = [
            {"ticker": e["ticker"], "published": e["published"].isoformat() if e["published"] else "",
             "title": e["title"], "what": e["what"], "story": e["story"]}
            for e in found
        ]  # fmt: skip
        recent += about(tonight, ticker, name)
        seen_words = recent + [t for t in tonight if t not in recent]
        repeats_of_old = [i for i in fresh if is_repeat(i, seen_words)]
        to_read = [i for i in fresh if not is_repeat(i, seen_words)]
        if repeats_of_old:
            logger.info(
                "Event watch %s: %d headline(s) repeat earlier news", ticker, len(repeats_of_old)
            )
        try:
            events, cost = (
                read_headlines(
                    client, ticker, name, to_read, model=model, recent=recent, today=today
                )
                if to_read
                else ([], 0.0)
            )
        except BudgetExceededError as e:
            logger.warning("Event watch: stopped at the OpenRouter cap (%s)", e)
            return found
        except Exception as e:  # noqa: BLE001 — unread headlines are retried tomorrow
            logger.warning("Event watch for %s failed (%s)", ticker, e)
            continue
        kept = {_key(ticker, e["title"]): e for e in events}
        repeats = {_key(ticker, a["title"]) for e in events for a in e["also"]}
        with get_session(db) as session:
            for k, i in ((_key(ticker, i["title"]), i) for i in fresh):
                e = kept.get(k)
                session.merge(
                    WatchNews(
                        key=k,
                        ticker=ticker,
                        published=i["published"].isoformat() if i["published"] else "",
                        title=i["title"],
                        source=i["source"],
                        url=i["url"],
                        read_on=today.isoformat(),
                        reader_model=model,
                        event=e is not None or k in repeats,
                        kind=e["kind"] if e else "",
                        what=e["what"] if e else "",
                        why=e["why"] if e else "",
                        direction=e["direction"] if e else "",
                        materiality=e["materiality"] if e else 0,
                        also_sources=", ".join(a["source"] for a in e["also"]) if e else "",
                        story=e["story"] if e else "",
                        followup=bool(e and e["update"]),
                    )
                )
        logger.info(
            "Event watch %s: %d new headline(s), %d event(s), $%.4f",
            ticker,
            len(fresh),
            len(events),
            cost,
        )
        found += events
    return found


# --- the email -----------------------------------------------------------------


def subject_part(event: dict[str, Any]) -> str:
    return f"{event['ticker']} {event['kind']}"


def event_block(event: dict[str, Any]) -> str:
    def e(x: Any) -> str:
        return html.escape(str(x or ""))

    arrow = {"positive": "▲ ", "negative": "▼ ", "mixed": "◆ "}.get(event["direction"], "")
    rows = [
        f"<b>{e(event['ticker'])} — {arrow}{e(event['kind'])}</b>: {e(event['what'])}",
        f"<i>Why it could matter:</i> {e(event['why'])}" if event["why"] else "",
        f'<a href="{e(event["url"])}">{e(event["title"])}</a> '
        f"<small>({e(event['source'])}, {e(event['published'])})</small>",
    ]
    if event["also"]:
        rows.append(
            "<small>Also reported by: "
            + ", ".join(f'<a href="{e(a["url"])}">{e(a["source"])}</a>' for a in event["also"])
            + "</small>"
        )
    return "<p>" + "<br>".join(r for r in rows if r) + "</p>"


__all__ = ["event_block", "new_watch_events", "read_headlines", "subject_part"]
