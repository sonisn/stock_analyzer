"""Portfolio analysis pipeline: SnapTrade holdings → analysis → email.

The email goes out weekly (Wednesday morning, scripts/crontab): the
holdings are kept 6-12 months and more, and a daily email was mostly
noise. `--snapshot-only` runs every weekday after the close instead:
the portfolio's value at the day's closes, no model calls, so the
performance, vs-SPY and goal-pace history stays daily and a deposit is
still told apart from a gain. It emails only on the rare day a holding
falls far past its usual move, a written call nears its strike
(reporting/drop_alert.py), or a holding files a 10-Q/10-K or a material
8-K (reporting/filing_alert.py, read on GLM-5.3 the same evening).
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from dotenv import load_dotenv

from ..agents.portfolio import PortfolioAgent
from ..agents.stock_views import is_equity
from ..config import Settings
from ..data import finnhub, yf_gateway
from ..data.brokerage import (
    fetch_account_sync_status,
    fetch_covered_call_obligations,
    fetch_portfolio_holdings,
    listed_tickers,
    stale_account_notes,
)
from ..data.chart_img import fetch_charts
from ..data.pricing import quotes_from_ticker_data, reconcile_prices
from ..logging import get_logger
from ..reporting.html import format_html
from ..reporting.smtp import SmtpServer

# Caching is disabled. To re-enable for iterating on email format without
# re-running data fetch + LLM:
#   from ..cache import FileCache
#   CACHE = FileCache("last_analysis.txt")
# Then in run_analysis(): check CACHE.read() first, write CACHE.write(result)
# at the end. Settings already has `use_cached_analysis` as the toggle.

logger = get_logger(__name__)

# Earnings standouts in the daily email: confirmed in the last N days, at
# most this many (each not held costs one long-term view, written once).
STANDOUT_EMAIL_DAYS = 5
MAX_STANDOUTS = 3


def _build_agent(settings: Settings) -> PortfolioAgent:
    return PortfolioAgent(
        "Portfolio Manager",
        settings.llm_provider,
        settings.llm_model,
        sentiment_provider=settings.sentiment_provider,
        sentiment_model=settings.sentiment_model,
        ticker_provider=settings.ticker_provider,
        ticker_model=settings.ticker_model,
        rerank_provider=settings.rerank_provider,
        rerank_model=settings.rerank_model,
        db_path=settings.discover_db_path,
        view_max_age_days=settings.stock_view_max_age_days,
        view_move_pct=settings.stock_view_move_pct,
    )


def portfolio_health(
    settings: Settings,
    holdings: dict[str, list[dict]],
    *,
    ticker_data: dict[str, dict] | None = None,
    prices: dict[str, float] | None = None,
    data_notes: list[str] | None = None,
    stale_accounts: list[str] | None = None,
    covered_calls: dict[str, dict] | None = None,
    roll_ideas: dict[str, str] | None = None,
    sector_rotation: dict | None = None,
    backlog: dict | None = None,
    optionable: set[str] | None = None,
    world_markets: list[dict] | None = None,
):
    """The deterministic PortfolioHealth (reporting/health.py) with the live
    data sources wired in. None when disabled or on any failure — the daily
    email must still go out."""
    if not settings.portfolio_health:
        return None
    from ..reporting.health import build_portfolio_health

    prices = prices or {}
    src = _LiveHealthSources(settings, holdings, prices, ticker_data, sector_rotation)
    try:
        return build_portfolio_health(
            holdings,
            prices=prices,
            data_notes=data_notes,
            stale_accounts=stale_accounts,
            covered_calls=covered_calls,
            roll_ideas=roll_ideas,
            sector_rotation=sector_rotation,
            backlog=backlog,
            optionable=optionable,
            options_accounts=settings.options_accounts,
            world_markets=world_markets,
            max_sector_pct=settings.discover_max_sector_pct,
            sector_of=src.sector_of,
            held_thesis_checks=src.held_thesis_checks,
            harvest=src.harvest,
            earnings=src.earnings,
            # With new ideas off, a sale line stops naming somewhere to
            # put the money: the pick pool it would draw from is the
            # thing being distrusted.
            reinvest=src.reinvest if settings.daily_email_new_ideas else None,
            income=src.income,
            add_on=src.add_on,
            earnings_results=src.earnings_results if ticker_data else None,
            pick_scorecard=src.pick_scorecard,
            standouts=src.standouts,
            insider_clusters=src.insider_clusters,
            fund_moves=src.fund_moves,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Portfolio health block failed (%s) — sending the email without it", e)
        return None


class _LiveHealthSources:
    """The data each portfolio-health check reads, fetched only when the
    check runs (build_portfolio_health isolates each one's failures)."""

    def __init__(
        self,
        settings: Settings,
        holdings: dict[str, list[dict]],
        prices: dict[str, float],
        ticker_data: dict[str, dict] | None,
        sector_rotation: dict | None,
    ) -> None:
        self.settings = settings
        self.db = settings.discover_db_path
        self.holdings = holdings
        self.prices = prices
        self.ticker_data = ticker_data
        self.sector_rotation = sector_rotation

    def sector_of(self, tickers: list[str]) -> dict[str, str]:
        from ..data.reference import profiles

        return {t: s for t, p in profiles(tickers, self.db).items() if (s := p.get("sector"))}

    def held_thesis_checks(self, held: set[str]) -> list[dict]:
        from ..data.eps_revisions import batch_eps_revisions
        from ..discover.tracking.thesis_tracker import (
            check_theses,
            load_open_picks,
            thesis_report_data,
        )

        picks = [p for p in load_open_picks(self.db) if p.ticker in held]
        if not picks:
            return []
        # Estimate cuts are what turn a price signal into a BROKEN thesis.
        revisions = batch_eps_revisions([p.ticker for p in picks])
        return thesis_report_data(check_theses(picks, eps_revisions=revisions))

    def harvest(self) -> list[dict]:
        from ..data.brokerage import fetch_account_meta, fetch_covered_call_obligations
        from ..data.transactions import fetch_transaction_history, to_tax_payloads
        from ..discover.planning.reinvest import sector_peers
        from ..discover.tax.tax_harvest import find_harvest_candidates, harvest_report_data
        from .rebalance import _build_position_splits

        splits = _build_position_splits(self.holdings, fetch_account_meta())
        lot_prices = {
            h["ticker"]: self.prices.get(str(h["ticker"]).upper()) or h.get("price")
            for items in self.holdings.values()
            for h in items
            if h.get("ticker")
        }
        return harvest_report_data(
            find_harvest_candidates(
                splits,
                lot_prices,
                to_tax_payloads(fetch_transaction_history(db_path=self.db)),
                # Same-sector names keep the exposure after a loss sale —
                # still a stock you do not own, so it follows the same
                # switch. The harvest itself stays either way.
                sector_peers(self.db, list(splits), held=set(splits))
                if self.settings.daily_email_new_ideas
                else {},
                min_loss_usd=self.settings.harvest_min_loss_usd,
                min_loss_pct=self.settings.harvest_min_loss_pct,
                # Shares backing a short call are not sellable, so they
                # are not harvestable either.
                covered_calls=fetch_covered_call_obligations(),
            )
        )

    def earnings(self, tickers: list[str]) -> dict[str, dict]:
        from ..data.earnings_calendar import batch_earnings_flags

        return batch_earnings_flags(tickers, within_days=7, db_path=self.db)

    def income(self, units: dict[str, float], values: dict[str, float]) -> dict:
        from ..data.transactions import fetch_cash_activity
        from ..discover.planning.income import dividend_income, forward_dividend_rates

        return dividend_income(
            units=units,
            values=values,
            rates=forward_dividend_rates(sorted(units)),
            received=fetch_cash_activity(days_back=370, db_path=self.db)["dividends"],
        )

    def add_on(self, **kwargs) -> list[dict]:
        from ..data.eps_revisions import batch_eps_revisions
        from ..discover.planning.add_on import add_on_candidates, price_vs_high

        def estimates_cut(tickers: list[str]) -> set[str]:
            revisions = batch_eps_revisions(tickers)
            return {t for t, r in revisions.items() if (r or {}).get("direction_30d") == "lowering"}

        return add_on_candidates(
            highs=price_vs_high(sorted(kwargs["values"])), estimates_cut=estimates_cut, **kwargs
        )

    def earnings_results(self) -> list[dict]:
        from ..data.eps_revisions import batch_eps_revisions
        from ..discover.tracking.post_earnings import recent_results, with_revisions

        recent = recent_results(self.ticker_data or {}, today=date.today())
        if not recent:
            return []
        return with_revisions(recent, batch_eps_revisions([r["ticker"] for r in recent]))

    def pick_scorecard(self) -> dict:
        from ..discover.tracking.pick_scorecard import pick_scorecard, suggestion_scorecard
        from ..ml.labels import label_candidates

        # The screen's survivors (the picks are among them), so the card can
        # set the picks against the screen's own choice. Only closed windows
        # are fetched, from the bar store the morning IBD job keeps current;
        # the monthly model review labels the rest of the candidates.
        label_candidates(self.db, only_passed=True)
        card = pick_scorecard(self.db)
        card["standouts"] = suggestion_scorecard(self.db, yf_gateway.daily_closes)
        card["insider"] = suggestion_scorecard(
            self.db, yf_gateway.daily_closes, action="INSIDER_BUYS"
        )
        return card

    def fund_moves(self, tickers: list[str]) -> dict[str, list[dict]]:
        from ..data.hedge_funds_13f import changes

        return changes(self.db, tickers)

    def insider_clusters(self) -> list[dict]:
        from ..data.insider_buying import clusters

        # New in the last few days, as for standouts; a cluster stands for
        # 90 days and would otherwise fill every email for three months.
        since = (date.today() - timedelta(days=STANDOUT_EMAIL_DAYS)).isoformat()
        return [c for c in clusters(self.db, today=date.today()) if c["formed_on"] >= since]

    def standouts(self) -> list[dict]:
        from ..discover.earnings_standouts import recent_standouts

        # Confirmed in the last few days: each shows in about three emails.
        return recent_standouts(self.db, days=STANDOUT_EMAIL_DAYS)[:MAX_STANDOUTS]

    def reinvest(self, held: set[str], over_cap: set[str], n: int) -> list[dict]:
        from ..discover.planning.reinvest import load_pick_pool, reinvest_ideas, with_sector_bias

        ideas = reinvest_ideas(load_pick_pool(self.db), held=held, avoid_sectors=over_cap, n=n)
        # The same rotation the report shows, so the tag on an idea and
        # the table above it can never disagree — and it is fetched once.
        return with_sector_bias(ideas, self.sector_rotation)


def attach_idea_details(health) -> list[str]:
    """Fetch market data for every stock the report suggests buying and
    hang it on `health`. Returns the tickers, in suggestion order.

    Deterministic — the same yfinance snapshot a holding's block is built
    from, with no model call: an idea is worth a chart, not another
    round of tokens.
    """
    from ..data.ticker import fetch_ticker_data
    from ..reporting.health import suggested_tickers

    if health is None:
        return []
    tickers = suggested_tickers(health)
    if not tickers:
        return []
    reasons = {i["ticker"]: i.get("reason") for i in health.reinvest if i.get("ticker")}
    for ticker in tickers:
        try:
            data = fetch_ticker_data(ticker)
        except Exception as e:  # noqa: BLE001 — one idea's data is not the email
            logger.warning("No market data for suggested %s (%s)", ticker, e)
            continue
        if not data:
            continue
        health.idea_details[ticker] = {**data, "reason": reasons.get(ticker)}
    return [t for t in tickers if t in health.idea_details]


def attach_standout_details(health, agent: PortfolioAgent) -> list[str]:
    """Market data and a long-term view for each earnings standout not
    held (a held one already has its own block). Returns their tickers.

    Separate from DAILY_EMAIL_NEW_IDEAS: standouts are a filtered handful
    confirmed by results, forecasts and the price, asked for in their own
    right. The view is one model call per new standout, reused after.
    """
    from ..data.ticker import fetch_ticker_data

    if health is None:
        return []
    out = []
    for s in health.standouts:
        ticker = s["ticker"]
        if ticker in health.values:
            continue
        try:
            data = fetch_ticker_data(ticker)
        except Exception as e:  # noqa: BLE001 — one standout's data is not the email
            logger.warning("No market data for standout %s (%s)", ticker, e)
            continue
        if not data:
            continue
        try:
            data["view"] = agent.idea_view(ticker, data)
        except Exception as e:  # noqa: BLE001
            logger.warning("Long-term view for standout %s failed (%s)", ticker, e)
        s["details"] = data
        out.append(ticker)
    return out


def held_backlog(tickers: list[str]) -> dict:
    """Contracted-but-undelivered revenue per holding, or {}.

    Free (SEC XBRL) and guarded: a company that does not tag the concept
    is simply absent, and a failure costs the section rather than the
    email.
    """
    try:
        from ..data.backlog import batch_rpo

        return batch_rpo(tickers)
    except Exception as e:  # noqa: BLE001
        logger.warning("Order-book data unavailable (%s)", e)
        return {}


def market_rotation() -> dict:
    """Six-month sector returns, or {} — one batch call, no LLM.

    Guarded: the report loses a table when it fails, not the email.
    """
    try:
        from ..data.sector_rotation import sector_rotation_summary

        return sector_rotation_summary()
    except Exception as e:  # noqa: BLE001
        logger.warning("Sector rotation unavailable (%s)", e)
        return {}


def roll_ideas_for(
    settings: Settings,
    covered_calls: dict[str, dict],
    prices: dict[str, float],
) -> dict[str, str]:
    """A costed roll for every written call the stock has run at.

    Only for positions close to their strike — a chain fetch per holding
    would be a lot of requests to tell you that a call 40% out of the
    money is fine. Never raises: a missing chain costs the suggestion,
    not the email.
    """
    from ..data.options_chain import fetch_chains
    from ..discover.options.cc_roll import roll_suggestion
    from ..reporting.health import ASSIGNMENT_WATCH_PCT

    at_risk = []
    for ticker, rec in (covered_calls or {}).items():
        strike, price = rec.get("lowest_strike"), prices.get(ticker.upper())
        if not strike or not price:
            continue
        if 0 <= (strike / price - 1) * 100 <= ASSIGNMENT_WATCH_PCT:
            at_risk.append(ticker)
    if not at_risk:
        return {}
    try:
        # Wide window: a roll that pays often sits past the band new
        # calls are written in, and the suggestion says so when it does.
        chains = fetch_chains(at_risk, dte_min=30, dte_max=500)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not fetch chains for a roll suggestion (%s)", e)
        return {}
    out = {}
    for ticker in at_risk:
        chain = chains.get(ticker)
        if chain is None or chain.source == "missing":
            continue
        try:
            idea = roll_suggestion(
                ticker=ticker,
                obligation=covered_calls[ticker],
                chain=chain,
                min_upside_pct=settings.cc_min_upside_pct,
                delta_max=settings.cc_target_delta_max,
                dte_max=settings.cc_dte_max,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("Roll suggestion for %s failed (%s)", ticker, e)
            continue
        if idea:
            out[ticker] = idea
    return out


def snapshot_account_values(
    holdings: dict[str, list[dict]],
    cash: dict[str, float],
    *,
    prices: dict[str, float] | None = None,
    options: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """{account label: {"value", "cash"[, "options"]}} for every account in
    either feed. `cash` should already be net of a sweep held as a position
    (`reporting.health.cash_net_of_sweep`); `options` is the market value of
    open option positions, negative when written.

    Every account is listed, including the empty ones: an account worth
    nothing today still has to be known to have been there, or the day it
    is funded reads as a gain."""
    from ..reporting.health import aggregate_positions

    out: dict[str, dict[str, float]] = {}
    for label, items in holdings.items():
        value = sum(p["value"] for p in aggregate_positions({label: items}, prices).values())
        out[label] = {"value": round(value, 2), "cash": 0.0}
    for label, amount in cash.items():
        out.setdefault(label, {"value": 0.0, "cash": 0.0})["cash"] = round(float(amount), 2)
    if options is not None:
        # Written for every account, 0 included: a stored "options" key is
        # how performance tells "measured, none open" from "not measured".
        for label in out.keys() | options.keys():
            entry = out.setdefault(label, {"value": 0.0, "cash": 0.0})
            entry["options"] = round(float(options.get(label, 0.0)), 2)
    return out


def record_portfolio_snapshot(
    settings: Settings,
    holdings: dict[str, list[dict]],
    *,
    prices: dict[str, float] | None = None,
) -> None:
    """Today's total value — holdings, open options at their mark, and cash
    not already counted as a sweep holding — for the portfolio-vs-SPY
    comparison. Skipped, not guessed, when cash or options can't be read."""
    from ..data.brokerage import fetch_account_cash, fetch_option_values
    from ..db.repository import record_snapshot
    from ..db.session import get_session
    from ..reporting.health import aggregate_positions, cash_net_of_sweep

    try:
        raw_cash = fetch_account_cash()
        if not raw_cash:
            logger.warning("No cash balance readable — portfolio snapshot skipped today")
            return
        options = fetch_option_values()
        if options is None:
            logger.warning("Option positions unreadable — portfolio snapshot skipped today")
            return
        cash = cash_net_of_sweep(holdings, raw_cash)
        value = sum(p["value"] for p in aggregate_positions(holdings, prices).values())
        with get_session(settings.discover_db_path) as session:
            record_snapshot(
                session,
                day=date.today().isoformat(),
                holdings_value=value + sum(options.values()),
                cash=sum(cash.values()),
                accounts=snapshot_account_values(holdings, cash, prices=prices, options=options),
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not record today's portfolio snapshot (%s)", e)


def goal_pace_for(settings: Settings) -> dict:
    """The goal-pace line's numbers from the stored daily totals (today's
    included), or {} when no goal is set or nothing is stored."""
    if not settings.goal_target_usd or not settings.goal_date:
        return {}
    from ..db.repository import fetch_snapshots
    from ..db.session import get_session
    from ..discover.planning.goal_pace import goal_pace
    from .plan_check import monthly_contribution

    try:
        with get_session(settings.discover_db_path) as session:
            totals = [
                (date.fromisoformat(str(s.day)[:10]), float(s.total))
                for s in fetch_snapshots(session)
            ]
        monthly, _ = monthly_contribution(settings, date.today())
    except Exception as e:  # noqa: BLE001 — one line of the email, not a dependency
        logger.warning("Goal pace unavailable (%s)", e)
        return {}
    return (
        goal_pace(
            totals, target=settings.goal_target_usd, goal_date=settings.goal_date, monthly=monthly
        )
        or {}
    )


def market_checks_for(settings: Settings, held: list[str]) -> list[dict]:
    """Holdings whose IBD-style ratings turned (reporting/leaders), or []."""
    from ..reporting.leaders import holding_checks

    try:
        return holding_checks(settings.discover_db_path, held, today=date.today())
    except Exception as e:  # noqa: BLE001 — one section of the email, not a dependency
        logger.warning("Market re-check prompts unavailable (%s)", e)
        return []


def sector_trends_for(settings: Settings, health) -> list[dict]:
    """Direction of the sectors you hold (reporting/leaders), or []."""
    from ..reporting.leaders import held_sector_trends

    try:
        return held_sector_trends(settings.discover_db_path, health.sector_by_ticker, health.values)
    except Exception as e:  # noqa: BLE001 — one line of the email, not a dependency
        logger.warning("Sector trends unavailable (%s)", e)
        return []


def record_daily_suggestions(settings: Settings, health) -> None:
    """Keep today's actionable advice for the quarterly review. Never
    blocks the email."""
    if health is None:
        return
    from ..db.repository import record_suggestions
    from ..db.session import get_session
    from ..reporting.health import suggestion_rows

    try:
        rows = suggestion_rows(health, today=date.today().isoformat())
        if rows:
            with get_session(settings.discover_db_path) as session:
                added = record_suggestions(session, rows)
            logger.info("Recorded %d new suggestion(s) for the quarterly review", added)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not record today's suggestions (%s)", e)


def run_analysis(
    settings: Settings,
    holdings: dict[str, list[dict]] | None = None,
    *,
    agent: PortfolioAgent | None = None,
) -> tuple[str, list[str]]:
    """Return (report_text, tickers). Tickers are exposed so callers can fetch
    per-ticker chart images for the email."""
    if holdings is None:
        holdings = fetch_portfolio_holdings()
    # A CUSIP for a revoked listing or a 401(k) commingled pool has no
    # quote, no news and nothing for a model to say — analyzing it costs a
    # fetch and an LLM call to produce an empty block.
    tickers, unlisted = listed_tickers(holdings)
    if unlisted:
        logger.info("Skipping %s — no market data for these symbols", ", ".join(unlisted))
    if not tickers:
        raise RuntimeError("No tickers returned from SnapTrade — check connected accounts.")
    logger.info("Analyzing %d tickers: %s", len(tickers), ", ".join(tickers))

    agent = agent or _build_agent(settings)
    text = agent.run_analysis(tickers, holdings=holdings)
    logger.info(
        "Long-term views: %d rewritten, %d reused from the database",
        agent.views_written,
        agent.views_reused,
    )
    return text, tickers


def build_email(
    result: str,
    health,
    chart_cids: dict[str, str],
    ticker_data: dict[str, dict] | None = None,
) -> tuple[str, str]:
    """(subject, HTML body). With a health result, the email opens with the
    short "Decide today" list, the subject carries how many decisions are
    waiting, and flagged holdings are listed first. Each holding with
    analyst targets in `ticker_data` gets the target bar under its chart."""
    from ..reporting.health import (
        decision_count,
        flagged_tickers,
        render_decisions_html,
        render_health_html,
    )
    from ..reporting.target_bar import analyst_target_html

    extras = {t.upper(): analyst_target_html(d) for t, d in (ticker_data or {}).items()}
    extras = {t: h for t, h in extras.items() if h}
    day = date.today().strftime("%b-%d")
    if health is None:
        subject = f"Portfolio Analysis - {day}"
        return subject, format_html(
            result, title=subject, chart_cids=chart_cids, ticker_extras=extras
        )
    n = decision_count(health)
    subject = f"Portfolio {day}: " + (f"{n} to decide" if n else "nothing to decide")
    return subject, format_html(
        result,
        title=f"Portfolio Analysis - {day}",
        chart_cids=chart_cids,
        health_html=render_decisions_html(health) + render_health_html(health),
        first_tickers=flagged_tickers(health),
        ticker_extras=extras,
    )


def _record_run_health(
    agent: PortfolioAgent, tickers: list[str], extra: list[str], charts: dict[str, bytes]
) -> list[str]:
    """Count what the email carries against what it should (run_health.py)."""
    from ..run_health import record, shortfalls

    data = agent.ticker_data or {}
    # A money-market fund has no chart; an unknown holding is expected to.
    chartable = [t for t in tickers if t not in data or is_equity(data[t])] + extra
    # A holding without data is in agent.failures, named.
    delivered = {"charts": (len([t for t in chartable if t in charts]), len(chartable))}
    problems = shortfalls(delivered, agent.failures)
    # Headlines: a quiet week leaves a few holdings without news, so only
    # most of them coming back empty is a fault — Yahoo's news endpoint
    # broke under yfinance 1.7 (Nov 2026) and three emails went out with
    # no company news while every run reported healthy.
    equities = [t for t, d in data.items() if is_equity(d)]
    with_news = sum(1 for t in equities if data[t].get("news"))
    delivered["headlines"] = (with_news, len(equities))
    if equities and with_news < len(equities) / 2:
        problems.append(f"headlines {with_news}/{len(equities)}")
    record("portfolio", delivered, problems)
    return problems


def _chart_cid(ticker: str) -> str:
    # Periods/dashes are valid in CIDs but normalize for safety.
    return "chart-" + ticker.replace(".", "-").replace("/", "-")


def closing_series(tickers: list[str], *, today: date) -> dict[str, list[tuple[date, float]]]:
    """{ticker: [(day, close), ...]} for ~4 months, from the bar store (one
    batched download for whatever it lacks) — enough for a holding's usual
    daily move as well as today's close."""
    closes = yf_gateway.daily_closes(tickers, today - timedelta(days=130), what="snapshot")
    return {
        t.upper(): list(zip(c["date"].to_list(), c["Close"].to_list(), strict=True))
        for t, c in closes.items()
        if c.height
    }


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


def stored_totals(settings: Settings) -> list[tuple[date, float]]:
    """[(day, total)] from portfolio_snapshots, oldest first."""
    from ..db.repository import fetch_snapshots
    from ..db.session import get_session

    with get_session(settings.discover_db_path) as session:
        return [
            (date.fromisoformat(str(s.day)[:10]), float(s.total)) for s in fetch_snapshots(session)
        ]


def portfolio_drawdown_for(settings: Settings, *, today: date) -> dict:
    """The weekly email's drawdown line: {pct, loss, peak, peak_day, spy_pct},
    or {} when there is no history or the portfolio is near its high."""
    from ..reporting.portfolio_drawdown import change_between, drawdown

    try:
        dd = drawdown(stored_totals(settings))
        if dd is None or dd.pct < 1:
            return {}
        spy = closing_series(["SPY"], today=today).get("SPY") or []
        return {
            "pct": dd.pct,
            "loss": dd.loss,
            "peak": dd.peak,
            "peak_day": dd.peak_day.isoformat(),
            "spy_pct": change_between(spy, dd.peak_day, dd.day),
        }
    except Exception as e:  # noqa: BLE001 — one line of the email, not a dependency
        logger.warning("Portfolio drawdown unavailable (%s)", e)
        return {}


def concentration_for(settings: Settings, health) -> dict:
    """Correlated groups and volatility caps (discover/planning/concentration.py) as
    plain data for the email, or {}."""
    from ..discover.planning.concentration import as_dict, load_and_assess

    if health is None or not health.values:
        return {}
    try:
        result = load_and_assess(
            health.values, total=sum(health.values.values()), settings=settings
        )
    except Exception as e:  # noqa: BLE001 — one section of the email, not a dependency
        logger.warning("Concentration check unavailable (%s)", e)
        return {}
    return {**as_dict(result), "core_fund": settings.core_fund} if result is not None else {}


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


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-portfolio", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--snapshot-only",
        action="store_true",
        help="record today's portfolio value at the close; email only an unusual drop",
    )
    args = parser.parse_args()
    load_dotenv()
    # Pacing knobs live in the environment, and these modules are
    # imported before `.env` is loaded — re-read them now.
    yf_gateway.reload_from_env()
    finnhub.reload_from_env()
    settings = Settings.from_env()
    if args.snapshot_only:
        snapshot_only(settings, today=date.today())
        return

    holdings = fetch_portfolio_holdings()
    agent = _build_agent(settings)
    result, tickers = run_analysis(settings, holdings, agent=agent)
    # One price per ticker — the live quotes the run just fetched — so a
    # stale brokerage feed can't inflate the value, the sector weights or
    # the snapshot the quarterly vs-SPY return is built from.
    prices, price_notes = reconcile_prices(
        holdings,
        quotes_from_ticker_data(agent.ticker_data),
        prev_closes=quotes_from_ticker_data(agent.ticker_data, "prev_close_value"),
    )
    # A broker that has stopped syncing reports July's shares, cash and
    # prices as if they were today's, so name the account instead of
    # quietly valuing stale data.
    stale = stale_account_notes(fetch_account_sync_status())
    # The exchanges that priced these holdings overnight. Guarded: a
    # missing index is context lost, not an email lost.
    try:
        from ..data.world_markets import fetch_world_markets

        world = fetch_world_markets()
    except Exception as e:  # noqa: BLE001
        logger.warning("World markets unavailable (%s)", e)
        world = []
    # Shares backing a written call are already promised, so every sale
    # suggestion below has to say what closing the position would take.
    try:
        covered_calls = fetch_covered_call_obligations()
    except Exception as e:  # noqa: BLE001
        logger.warning("Covered-call positions unavailable (%s)", e)
        covered_calls = {}
    _, unlisted = listed_tickers(holdings)
    if unlisted:
        price_notes.append(
            "no market data for " + ", ".join(unlisted) + " — held and valued, but not analyzed"
        )
    health = portfolio_health(
        settings,
        holdings,
        ticker_data=agent.ticker_data,
        prices=prices,
        roll_ideas=roll_ideas_for(settings, covered_calls, prices),
        sector_rotation=market_rotation(),
        # Signed orders not yet delivered — the one forward number in the
        # email that is not a forecast.
        backlog=held_backlog(tickers),
        data_notes=price_notes,
        stale_accounts=stale,
        covered_calls=covered_calls,
        # A money-market fund has no options chain, whatever its quote
        # looks like — SPAXX's 20,846 units are not 208 contracts.
        optionable={t.upper() for t, d in (agent.ticker_data or {}).items() if is_equity(d)}
        or None,
        world_markets=world,
    )
    record_daily_suggestions(settings, health)
    record_portfolio_snapshot(settings, holdings, prices=prices)
    if health is not None:
        health.goal_pace = goal_pace_for(settings)
        health.market_checks = market_checks_for(settings, list(health.values))
        health.sector_trends = sector_trends_for(settings, health)
        health.concentration = concentration_for(settings, health)
        health.portfolio_drawdown = portfolio_drawdown_for(settings, today=date.today())
        from ..reporting.portfolio_drawdown import latest_market

        health.market = latest_market(settings.discover_db_path) or {}
    if not settings.email_to:
        logger.error("EMAIL_TO not set; printing report instead of emailing")
        print(result)
        return

    # A suggested stock gets the same look as a held one: its own chart,
    # trends and valuation. Without it an idea is a ticker and a
    # sentence, which is not enough to act on.
    ideas = attach_idea_details(health) if settings.daily_email_new_ideas else []
    standouts = attach_standout_details(health, agent)
    extra = [t for t in dict.fromkeys(ideas + standouts) if t not in tickers]
    charts = fetch_charts(tickers + extra)
    problems = _record_run_health(agent, tickers, extra, charts)
    if problems and health is not None:
        health.data_notes.append("this run fell short: " + "; ".join(problems))
    chart_cids = {t: _chart_cid(t) for t in charts}
    inline_images = {_chart_cid(t): data for t, data in charts.items()}
    for ticker in ideas:
        if ticker in charts and health is not None:
            health.idea_details[ticker]["chart_cid"] = _chart_cid(ticker)
    for s in health.standouts if health is not None else []:
        if s.get("details") and s["ticker"] in charts:
            s["details"]["chart_cid"] = _chart_cid(s["ticker"])

    subject, body = build_email(result, health, chart_cids, agent.ticker_data)
    SmtpServer().send_email(
        settings.email_to,
        subject,
        body,
        content_type="html",
        inline_images=inline_images or None,
    )


if __name__ == "__main__":
    main()
