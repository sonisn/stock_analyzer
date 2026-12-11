"""One price per ticker, and what the fix protects.

The case these come from: one account once priced a holding 12% above
the live quote the other accounts agreed on, and the overstatement fed
the sector weights, the add-on sizing and the snapshot the quarterly
vs-SPY return is built from. The holdings here are made up.
"""

from __future__ import annotations

from stock_analyzer.data.positions import aggregate_positions
from stock_analyzer.data.pricing import quotes_from_ticker_data, reconcile_prices
from stock_analyzer.reporting.health import build_portfolio_health

HOLDINGS = {
    "Brokerage Individual": [
        {"ticker": "BE", "units": 12.5, "price": 249.94, "average_purchase_price": 270.0}
    ],
    "Traditional IRA": [
        {"ticker": "BE", "units": 210.0, "price": 250.0, "average_purchase_price": 200.0}
    ],
    "HSA Brokerage ...901": [
        {"ticker": "BE", "units": 45.0, "price": 280.0, "average_purchase_price": 110.0}
    ],
}
LIVE = {"BE": 250.0}


def test_stale_account_price_does_not_inflate_the_value():
    prices, notes = reconcile_prices(HOLDINGS, LIVE)
    assert prices["BE"] == 250.0
    assert any("HSA" in n and "BE" in n for n in notes)

    stale = sum(p["value"] for p in aggregate_positions(HOLDINGS).values())
    fixed = sum(p["value"] for p in aggregate_positions(HOLDINGS, prices).values())
    # 45 HSA shares overstated by $30 each, less a 6c correction on the
    # brokerage slice, which was a hair low.
    assert round(stale - fixed) == 1349


def test_prices_within_tolerance_are_not_flagged():
    _, notes = reconcile_prices(
        {"A": [{"ticker": "BE", "units": 1, "price": 265.57}]}, {"BE": 265.63}
    )
    assert notes == []


def test_without_a_quote_accounts_are_averaged_not_left_to_disagree():
    """One holding must not be worth two amounts in the same report."""
    prices, notes = reconcile_prices(HOLDINGS, {})
    assert 249.94 < prices["BE"] < 280.0
    assert notes == []  # nothing to compare against, so nothing to claim


def test_quotes_come_from_what_the_run_already_fetched():
    assert quotes_from_ticker_data(
        {"BE": {"price_value": 265.63}, "SPAXX": {"price_value": None}, "X": {}}
    ) == {"BE": 265.63}


def test_a_position_with_no_cost_basis_is_not_counted_as_pure_profit():
    holdings = {
        "IRA": [
            {"ticker": "NVDA", "units": 10, "price": 200.0, "average_purchase_price": 150.0},
            # Transferred in with no cost basis: worth $20k, cost unknown.
            {"ticker": "SPAXX", "units": 20_000, "price": 1.0, "average_purchase_price": 0},
        ]
    }
    h = build_portfolio_health(holdings)
    assert h.snapshot["value"] == 22_000  # still counted as portfolio value
    assert h.snapshot["unrealized"] == 500  # only NVDA's gain, not SPAXX's $20k
    assert round(h.snapshot["unrealized_pct"], 2) == 33.33
    assert any("SPAXX" in note for note in h.data_notes)


def test_price_notes_reach_the_email():
    from stock_analyzer.reporting.health_html import render_health_html

    h = build_portfolio_health(HOLDINGS, prices={"BE": 250.0}, data_notes=["BE priced +12% off"])
    assert "BE priced +12% off" in render_health_html(h)


def test_a_broker_pricing_at_the_previous_close_is_not_called_stale():
    """The Traditional IRA quotes yesterday's close all day (OKLO $30.01
    on 10/16 = the 10/15 close); that lag is not a stale feed."""
    holdings = {"Traditional IRA": [{"ticker": "OKLO", "units": 100, "price": 30.01}]}
    prices, notes = reconcile_prices(holdings, {"OKLO": 27.97}, prev_closes={"OKLO": 30.01})
    assert prices["OKLO"] == 27.97  # still valued at the live quote
    assert notes == []


def test_a_price_matching_neither_close_is_still_flagged():
    _, notes = reconcile_prices(HOLDINGS, LIVE, prev_closes={"BE": 251.0})
    assert any("HSA" in n and "BE" in n for n in notes)
