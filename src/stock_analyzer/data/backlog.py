"""The book: revenue already contracted but not yet delivered.

Everything forward-looking in the pipeline is somebody's opinion —
analyst targets, forward P/E, EPS revisions. Remaining performance
obligations are not an opinion: they are signed orders the company has
told the SEC it has not delivered yet, tagged in every 10-Q and 10-K as
`RevenueRemainingPerformanceObligation`.

It matters because price and book can say opposite things. On
2026-09-20 the daily email called AVGO's thesis BROKEN — below its
200-day average, lagging SPY by 17 points, analysts cutting EPS — while
its contracted book had gone $45.0B → $164.6B → $179.2B over two
quarters. POWL was flagged at -26.4% and offered as a tax-loss sale with
its book up 50% ($1.6B → $2.4B). Both may still be sells; neither should
be sold without that fact in view.

Free, from the SEC's XBRL API through the client `sec_edgar` already
uses. Every fact carries the date it was FILED, so this is point-in-time
by construction — usable in a backtest without look-ahead, which
yfinance's forward estimates are not.

Not every company tags it: ANET's last fact is from 2022, and banks and
retailers have none at all. So it is evidence where present and never a
filter that penalizes absence.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import date
from typing import Any

from ..logging import get_logger
from . import fetch_cache, yf_gateway
from .sec_edgar import HTTP, load_ticker_cik_map

logger = get_logger(__name__)

_CONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/"
    "RevenueRemainingPerformanceObligation.json"
)

# A fact this old is history, not a current book: companies that stopped
# tagging the concept would otherwise look like they still report it.
MAX_FACT_AGE_DAYS = 200
# How far from exactly a year back a fact may sit and still count as the
# year-ago comparison (fiscal quarters drift against the calendar).
_YEAR_AGO_WINDOW = (300, 430)


def _day(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except TypeError, ValueError:
        return None


def fetch_rpo(
    ticker: str, *, as_of: date | None = None, strict: bool = False
) -> dict[str, Any] | None:
    """Contracted-but-undelivered revenue for `ticker`, or None.

    `as_of` keeps only facts already FILED by that date, which is what
    makes this safe to use in a backtest: the book AVGO disclosed on
    2026-09-10 did not exist for anyone on 2026-08-01.

    `strict` raises on a failed request instead of returning None, so a
    caller that caches "no book" can tell it from "could not ask"; a 404
    (the company never tagged the concept) is None either way.
    """
    cik = load_ticker_cik_map().get(ticker.upper())
    if not cik:
        return None
    try:
        body = HTTP.get_json(_CONCEPT_URL.format(cik=cik))
    except Exception as e:  # noqa: BLE001 — a missing concept is normal
        if strict and getattr(e, "status", None) != 404:
            raise
        logger.debug("No RPO concept for %s (%s)", ticker, e)
        return None

    facts = (body.get("units") or {}).get("USD") or []
    # One value per period end, preferring the most recently filed —
    # an amended filing restates the same quarter.
    by_end: dict[date, dict[str, Any]] = {}
    for fact in facts:
        end, filed = _day(fact.get("end")), _day(fact.get("filed"))
        value = fact.get("val")
        if end is None or filed is None or value is None:
            continue
        if as_of and filed > as_of:
            continue
        seen = by_end.get(end)
        if seen is None or filed >= seen["filed"]:
            by_end[end] = {
                "period_end": end,
                "filed": filed,
                "value": float(value),
                "form": fact.get("form"),
            }
    if not by_end:
        return None

    history = [by_end[end] for end in sorted(by_end)]
    latest = history[-1]
    horizon = as_of or date.today()
    if (horizon - latest["period_end"]).days > MAX_FACT_AGE_DAYS:
        logger.debug(
            "%s last tagged an RPO for %s — treating it as no longer reported",
            ticker,
            latest["period_end"],
        )
        return None

    prior = history[-2] if len(history) > 1 else None
    year_ago = None
    for row in reversed(history[:-1]):
        gap = (latest["period_end"] - row["period_end"]).days
        if _YEAR_AGO_WINDOW[0] <= gap <= _YEAR_AGO_WINDOW[1]:
            year_ago = row
            break

    def change(previous: dict[str, Any] | None) -> float | None:
        if not previous or not previous["value"]:
            return None
        return (latest["value"] / previous["value"] - 1) * 100

    return {
        "ticker": ticker.upper(),
        "value": latest["value"],
        "period_end": latest["period_end"].isoformat(),
        "filed": latest["filed"].isoformat(),
        "form": latest["form"],
        "qoq_pct": change(prior),
        "yoy_pct": change(year_ago),
        "history": [
            {**row, "period_end": row["period_end"].isoformat(), "filed": row["filed"].isoformat()}
            for row in history[-8:]
        ],
    }


# Cached in place of None for a name that tags no book, so the ~64% that
# never do are not asked again on every run (the cache drops None).
_UNTAGGED: dict[str, Any] = {"untagged": True}


def batch_rpo(
    tickers: list[str],
    *,
    as_of: date | None = None,
    refresh: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """`fetch_rpo` across tickers, skipping the ones that do not tag it.

    Today's answers go through the week-long fetch cache (a book only
    changes with a 10-Q), so a discover run asks the SEC only for names it
    has not seen this week; `refresh` renews some anyway. A point-in-time
    `as_of` read is never cached."""
    wanted = [t.upper() for t in tickers]
    if as_of is not None:
        return {
            t: r
            for t, r in yf_gateway.map_symbols(
                lambda t: fetch_rpo(t, as_of=as_of), wanted, workers=3
            )
            if r
        }

    def ask(ticker: str) -> dict[str, Any] | None:
        try:
            return fetch_rpo(ticker, strict=True) or _UNTAGGED
        except Exception as e:  # noqa: BLE001 — retried next run, not cached
            logger.debug("RPO fetch failed for %s (%s)", ticker, e)
            return None

    def fetch(todo: list[str]) -> Iterator[tuple[str, Any]]:
        yield from yf_gateway.map_symbols(ask, todo, workers=3)

    answers = fetch_cache.fetch_many(
        "contracted_book", wanted, fetch, refresh=[t.upper() for t in refresh]
    )
    return {t: r for t, r in answers.items() if not r.get("untagged")}


def coverage_years(rpo_value: float | None, revenue_ttm: float | None) -> float | None:
    """The book measured in years of current revenue.

    A number above 1 means more is already contracted than the company
    sold in the last twelve months.
    """
    if not rpo_value or not revenue_ttm or revenue_ttm <= 0:
        return None
    return rpo_value / revenue_ttm


def money(value: float) -> str:
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.1f}B"
    return f"${value / 1e6:,.0f}M"


def backlog_note(rec: dict[str, Any] | None, *, revenue_ttm: float | None = None) -> str:
    """One line describing the book, or "".

    Deliberately states the growth and the as-of date together: a book is
    a quarterly disclosure, so "up 50%" without "as of 2026-06-30, filed
    2026-08-04" invites reading it as today's news.
    """
    if not rec or not rec.get("value"):
        return ""
    parts = [f"contracted book {money(rec['value'])} as of {rec['period_end']}"]
    if rec.get("yoy_pct") is not None:
        parts.append(f"{rec['yoy_pct']:+.0f}% over a year")
    elif rec.get("qoq_pct") is not None:
        parts.append(f"{rec['qoq_pct']:+.0f}% over the quarter")
    coverage = coverage_years(rec.get("value"), revenue_ttm)
    if coverage:
        parts.append(f"{coverage:.1f}x trailing revenue")
    return ", ".join(parts) + f" (filed {rec['filed']})"


def rpo_in(facts: list[dict[str, Any]], accession: str) -> str | None:
    """The book as tagged in filing `accession`, with the year-ago figure
    when one was filed by then — one line for the filing reader, or None
    when this filing tags none.

    Point-in-time by the accession, not by today: the reader also reads a
    stock's previous filing, whose book `fetch_rpo` would call stale. Named
    as the tag says, "remaining performance obligations": a company's own
    "backlog" can count orders RPO leaves out.
    """
    rows: list[tuple[date, date, float, Any]] = []  # (end, filed, value, accession)
    for f in facts:
        end, filed = _day(f.get("end")), _day(f.get("filed"))
        if end and filed and f.get("val") is not None:
            rows.append((end, filed, float(f["val"]), f.get("accn")))
    own = [r for r in rows if r[3] == accession]
    if not own:
        return None
    # A 10-K can tag the prior year-end too; the filing's own date is the latest.
    end, filed, value, _ = max(own, key=lambda r: r[0])
    line = f"{money(value)} as of {end.isoformat()}"
    year_ago = [
        r
        for r in rows
        if r[1] <= filed and _YEAR_AGO_WINDOW[0] <= (end - r[0]).days <= _YEAR_AGO_WINDOW[1]
    ]
    if year_ago:
        # The latest such date, as most recently filed: an amendment restates.
        then_end, _, then, _ = max(year_ago, key=lambda r: (r[0], r[1]))
        if then:
            line += (
                f", {money(then)} as of {then_end.isoformat()} "
                f"({(value / then - 1) * 100:+.0f}% over the year)"
            )
    return line


def filed_rpo(filing: dict[str, Any]) -> str | None:
    """`rpo_in` for a filing (one free SEC request); None when it has no
    CIK, the company doesn't tag the concept, or the SEC didn't answer."""
    cik, acc = filing.get("cik"), filing.get("accession")
    if not cik or not acc:
        return None
    try:
        body = HTTP.get_json(_CONCEPT_URL.format(cik=int(cik)))
    except Exception as e:  # noqa: BLE001 — untagged is normal; the reader goes without
        logger.debug("%s: no RPO concept (%s)", filing.get("ticker"), e)
        return None
    return rpo_in((body.get("units") or {}).get("USD") or [], acc)


__all__ = [
    "MAX_FACT_AGE_DAYS",
    "backlog_note",
    "batch_rpo",
    "coverage_years",
    "fetch_rpo",
    "filed_rpo",
    "rpo_in",
]


def backlog_block(books: dict[str, dict[str, Any]]) -> str:
    """The order book behind each holding, for the rebalancer's prompt.

    A sale decision reads price, trend and estimates — all of which are
    opinions about the future. Remaining performance obligations are the
    one forward-looking number that is already signed, and they can point
    the other way: AVGO's thesis was called broken while its book grew
    552%. Absence means the company does not tag the concept, never that
    the book is empty, so a name without a row must not be penalised.
    """
    rows = []
    for ticker in sorted(books):
        rec = books[ticker] or {}
        value = rec.get("value")
        if not value:
            continue
        yoy, qoq = rec.get("yoy_pct"), rec.get("qoq_pct")
        parts = [f"  {ticker}: {money(float(value))} contracted"]
        if yoy is not None:
            parts.append(f"{yoy:+.0f}% YoY")
        if qoq is not None:
            parts.append(f"{qoq:+.0f}% QoQ")
        if rec.get("period_end"):
            parts.append(f"as of {rec['period_end']}")
        rows.append(", ".join(parts))
    if not rows:
        return ""
    return (
        "CONTRACTED BOOK (SEC-filed remaining performance obligations)\n"
        "Revenue already under contract and not yet delivered — signed orders,\n"
        "not an analyst forecast. A book growing fast argues against trimming\n"
        "the name; a shrinking one supports a sale. Holdings with no row do not\n"
        "tag the concept and must NOT be treated as having no backlog.\n" + "\n".join(rows)
    )
