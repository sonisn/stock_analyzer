"""The evening job (`analyze-portfolio --snapshot-only`, every weekday at
18:30 NY): record the portfolio's value at the day's closes, then email
only when something happened — a holding fell far past its usual move, a
written call neared its strike (reporting/drop_alert.py), a holding filed
a 10-Q/10-K or material 8-K (reporting/filing_alert.py), its company made
news (reporting/event_watch.py, grouped by reporting/news_digest.py), or
the whole portfolio fell another step below its high
(reporting/portfolio_drawdown.py). No Claude calls; filings and headlines
are read on open models."""

from __future__ import annotations

import re
from datetime import date, timedelta

from ..config import Settings
from ..data import yf_gateway
from ..data.brokerage import fetch_portfolio_holdings, listed_tickers
from ..data.portfolio_values import closing_series, record_portfolio_snapshot, stored_totals
from ..data.pricing import reconcile_prices
from ..logging import get_logger
from ..reporting.smtp import SmtpServer

logger = get_logger(__name__)


def _thesis_checks(db: str, held: set[str]) -> list[dict]:
    """The stored-pick thesis check for `held` (INTACT/WATCH/BROKEN/...)."""
    from ..data.eps_revisions import batch_eps_revisions
    from ..discover.tracking.thesis_tracker import check_theses, load_open_picks, thesis_report_data

    picks = [p for p in load_open_picks(db) if p.ticker in held]
    if not picks:
        return []
    revisions = batch_eps_revisions([p.ticker for p in picks])
    return thesis_report_data(check_theses(picks, eps_revisions=revisions))


def holding_filings(settings: Settings, tickers: list[str], *, today: date) -> list[dict]:
    """The holdings' SEC filings not read yet, read now on the reader model
    (reporting/filing_alert.py). [] without an OpenRouter key, or on any
    failure — the price alerts still go out."""
    from ..openrouter import client_from_settings
    from ..reporting.filing_alert import new_holding_filings, summary_line

    client = client_from_settings(settings)
    if client is None or not settings.holding_filing_alerts:
        return []
    watched = frozenset(settings.event_watch_tickers)
    try:
        found = new_holding_filings(
            client,
            settings.discover_db_path,
            # A watched company's filings count whether or not it is held.
            [*tickers, *(t for t in watched if t not in tickers)],
            today=today,
            model=settings.openrouter_reader_model,
            watched=watched,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Holding filing check failed (%s)", e)
        return []
    for item in found:
        logger.info("New holding filing: %s", summary_line(item))
    return found


_FUND_TITLE = re.compile(r"\b(ETF|FUNDS?|INDEX)\b", re.IGNORECASE)

# Holdings the press calls by another name than their SEC title: the title
# found 6 TSM and 1 SpaceX headline(s) on 2026-11-20 where these found 17 and 28.
_PRESS_NAME = {"TSM": "TSMC", "SPCX": "SpaceX"}


def watched_companies(
    settings: Settings, held: list[str], titles: dict[str, str]
) -> dict[str, str]:
    """{ticker: company name} for the news watch: EVENT_WATCH_TICKERS, then
    (EVENT_WATCH_HOLDINGS) each holding that is a company — one with an SEC
    company title that doesn't read as a fund. VOO, SPAXX and the like have
    no company news worth an alert."""
    out = {t: titles.get(t) or t for t in settings.event_watch_tickers}
    if settings.event_watch_holdings:
        for t in held:
            title = titles.get(t)
            if t not in out and title and not _FUND_TITLE.search(title):
                out[t] = _PRESS_NAME.get(t, title)
    return out


def watch_events(settings: Settings, held: list[str], *, today: date) -> list[dict]:
    """News events for the watched companies (watched_companies;
    reporting/event_watch.py), read on OPENROUTER_NEWS_MODEL. [] when none
    are watched, without an OpenRouter key, or on any failure — the other
    alerts still go out."""
    if not settings.event_watch_tickers and not settings.event_watch_holdings:
        return []
    from ..data.sec_edgar import load_ticker_titles
    from ..openrouter import client_from_settings
    from ..reporting.event_watch import new_watch_events

    client = client_from_settings(settings)
    if client is None:
        return []
    try:
        names = watched_companies(settings, held, load_ticker_titles())
        if not names:
            return []
        return new_watch_events(
            client,
            settings.discover_db_path,
            names,
            today=today,
            model=settings.openrouter_news_model,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Event watch failed (%s)", e)
        return []


def holding_alerts(
    settings: Settings,
    tickers: list[str],
    series: dict[str, list[tuple[date, float]]],
    *,
    today: date,
    weights: dict[str, float] | None = None,
) -> None:
    """Email the day's unusual drops and covered calls nearing their strike
    (reporting/drop_alert.py). Silent on an ordinary day. `weights` (percent
    of the portfolio per ticker) only order and label the news groups."""
    from ..data.brokerage import fetch_covered_call_obligations
    from ..data.reference import profiles
    from ..discover.ibd_ratings import SECTOR_ETFS, SEMIS_INDUSTRY
    from ..reporting.drop_alert import add_context, build_alert, find_calls_near_strike, find_drops

    drops = find_drops(
        {t: series[t] for t in tickers if t in series},
        today=today,
        sigmas=settings.holding_alert_sigmas,
    )
    try:
        calls = fetch_covered_call_obligations()
    except Exception as e:  # noqa: BLE001
        logger.warning("Covered calls unreadable for the alert check (%s)", e)
        calls = {}
    near = find_calls_near_strike(
        calls, series, today=today, within_pct=settings.holding_alert_call_pct
    )
    if drops:
        db = settings.discover_db_path
        dropped = [d.ticker for d in drops]
        sectors = profiles(dropped, db)
        etf_for = {
            t: "SMH"
            if p.get("industry") == SEMIS_INDUSTRY
            else SECTOR_ETFS.get(p.get("sector") or "")
            for t, p in sectors.items()
        }
        etf_for = {t: e for t, e in etf_for.items() if e}
        series = {**series, **closing_series(sorted(set(etf_for.values())), today=today)}
        thesis = {c["ticker"]: c for c in _thesis_checks(db, set(dropped))}
        add_context(drops, series, db=db, sectors=sectors, etf_for=etf_for, thesis=thesis)
    filings = holding_filings(settings, tickers, today=today)
    events = watch_events(settings, tickers, today=today)
    day_moves = {
        t: round((bars[-1][1] / bars[-2][1] - 1) * 100, 2)
        for t, bars in series.items()
        if t in tickers and len(bars) > 1 and bars[-1][0] == today and bars[-2][1]
    }
    alert = build_alert(
        drops, near, filings, events, weights=weights, day_moves=day_moves, today=today
    )
    if alert is None:
        logger.info("Holding alerts: nothing unusual today")
        return
    subject, body = alert
    if not settings.email_to:
        print(subject)
        return
    SmtpServer().send_email(settings.email_to, subject, body, content_type="html")
    logger.info("Holding alert sent: %s", subject)


def drawdown_alert(
    settings: Settings,
    holdings: dict[str, list[dict]],
    *,
    prices: dict[str, float],
    today: date,
) -> None:
    """Email the evening the whole portfolio first falls another step below
    its 1-year high (reporting/portfolio_drawdown.py). Silent otherwise."""
    from ..discover.planning.concentration import as_dict, load_and_assess
    from ..reporting.health import aggregate_positions
    from ..reporting.portfolio_drawdown import (
        attribution,
        build_alert,
        change_between,
        drawdown,
        latest_market,
    )

    if settings.portfolio_drawdown_alert_pct <= 0:
        return
    dd = drawdown(
        stored_totals(settings),
        threshold=settings.portfolio_drawdown_alert_pct,
        step=settings.portfolio_drawdown_step_pct,
    )
    if dd is None or dd.day != today or not dd.is_new_step:
        if dd is not None:
            logger.info(
                "Portfolio %.1f%% below its %s high — no new alert step", dd.pct, dd.peak_day
            )
        return
    positions = aggregate_positions(holdings, prices)
    units = {t: float(p["units"]) for t, p in positions.items() if p.get("units")}
    values = {t: float(p["value"]) for t, p in positions.items() if p.get("value")}
    closes = yf_gateway.daily_closes(
        [*units, "SPY"], dd.peak_day - timedelta(days=7), what="drawdown_alert"
    )
    series = {
        t.upper(): list(zip(c["date"].to_list(), c["Close"].to_list(), strict=True))
        for t, c in closes.items()
        if c.height
    }
    conc = load_and_assess(values, total=dd.total, settings=settings)
    subject, body = build_alert(
        dd,
        spy_pct=change_between(series.get("SPY") or [], dd.peak_day, dd.day),
        movers=attribution(units, series, dd.peak_day, dd.day),
        concentration=as_dict(conc) if conc is not None else None,
        market=latest_market(settings.discover_db_path),
        core_fund=settings.core_fund,
    )
    if not settings.email_to:
        print(subject)
        return
    SmtpServer().send_email(settings.email_to, subject, body, content_type="html")
    logger.info("Drawdown alert sent: %s", subject)


def portfolio_weights(holdings: dict[str, list[dict]], prices: dict[str, float]) -> dict:
    """{ticker: percent of the portfolio's position value}, {} on any gap."""
    from ..reporting.health import aggregate_positions

    try:
        values = {
            t: float(p["value"])
            for t, p in aggregate_positions(holdings, prices).items()
            if p.get("value")
        }
    except Exception as e:  # noqa: BLE001 — only orders the news groups
        logger.info("Position weights unavailable for the alert (%s)", e)
        return {}
    total = sum(v for v in values.values() if v > 0)
    return {t: round(v / total * 100, 2) for t, v in values.items()} if total else {}


def snapshot_only(settings: Settings, *, today: date) -> None:
    """Record today's portfolio value at the closing prices, then check for
    an unusual drop worth an email. No model calls."""
    holdings = fetch_portfolio_holdings()
    tickers, _ = listed_tickers(holdings)
    series = closing_series([*tickers, "SPY"], today=today)
    quotes = {t: bars[-1][1] for t, bars in series.items() if t in tickers}
    prev_closes = {t: bars[-2][1] for t, bars in series.items() if t in tickers and len(bars) > 1}
    prices, notes = reconcile_prices(holdings, quotes, prev_closes=prev_closes)
    for note in notes:
        logger.info("Snapshot price note: %s", note)
    record_portfolio_snapshot(settings, holdings, prices=prices)
    logger.info("Portfolio snapshot recorded for %s (%d holdings)", today, len(tickers))
    # The day's closes for grading. The dashboard runs before they are
    # final (4:15 PM, 6:00 AM), so this evening job is the one that keeps
    # the record.
    try:
        from ..data.price_record import record_prices, record_tickers

        db = settings.discover_db_path
        record_prices(db, record_tickers(db, tickers), today=today)
    except Exception as e:  # noqa: BLE001 — the snapshot is already stored
        logger.warning("Price record failed (%s)", e)
    try:
        drawdown_alert(settings, holdings, prices=prices, today=today)
    except Exception as e:  # noqa: BLE001 — the snapshot is already stored
        logger.warning("Portfolio drawdown check failed (%s)", e)
    if not settings.holding_alerts:
        return
    try:
        holding_alerts(
            settings, tickers, series, today=today, weights=portfolio_weights(holdings, prices)
        )
    except Exception as e:  # noqa: BLE001 — the snapshot is already stored
        logger.warning("Holding alert check failed (%s)", e)
