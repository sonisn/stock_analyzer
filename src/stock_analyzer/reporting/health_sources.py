"""PortfolioHealth (reporting/health.py) with the live data sources wired in:
the theses, harvest lots, earnings, income, add-on, reinvestment ideas,
scorecard, standouts, insider clusters and fund moves each check reads,
fetched only when that check runs. Used by the weekly email and the
quarterly review."""

from __future__ import annotations

from datetime import date, timedelta

from ..config import Settings
from ..data import yf_gateway
from ..data.brokerage import fetch_covered_call_obligations
from ..logging import get_logger

logger = get_logger(__name__)


# Earnings standouts in the daily email: confirmed in the last N days, at
# most this many (each not held costs one long-term view, written once).
STANDOUT_EMAIL_DAYS = 5


MAX_STANDOUTS = 3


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
    from .health import build_portfolio_health

    prices = prices or {}
    src = LiveHealthSources(settings, holdings, prices, ticker_data, sector_rotation)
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
            follow_through=src.follow_through,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("Portfolio health block failed (%s) — sending the email without it", e)
        return None


class LiveHealthSources:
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
        from ..data.brokerage import fetch_account_meta
        from ..data.positions import build_position_splits
        from ..data.transactions import fetch_transaction_history, to_tax_payloads
        from ..discover.planning.reinvest import sector_peers
        from ..discover.tax.tax_harvest import find_harvest_candidates, harvest_report_data

        splits = build_position_splits(self.holdings, fetch_account_meta())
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
        # The open windows are marked from the same store: the picks and
        # the screens they came from, a few hundred names already on disk.
        card = pick_scorecard(self.db, closes=yf_gateway.daily_closes)
        card["standouts"] = suggestion_scorecard(self.db, yf_gateway.daily_closes)
        card["insider"] = suggestion_scorecard(
            self.db, yf_gateway.daily_closes, action="INSIDER_BUYS"
        )
        return card

    def follow_through(self) -> dict:
        from .follow_through import plan_follow_through

        return plan_follow_through(self.db, core_fund=self.settings.core_fund)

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
