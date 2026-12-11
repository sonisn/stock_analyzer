"""Premium written, told apart from option trading.

Measured on a real ledger: a called-away position graded as a sale into
strength, with the premium that paid for it invisible. And a ledger can
mix wheel income with speculation — a long call that lost money — which
cannot be summed. The trades here are made up.
"""

from __future__ import annotations

from datetime import date

from stock_analyzer.data.options_income import summarize_contracts, summarize_option_income


def _act(day, kind, units, amount, symbol):
    return {
        "trade_date": day,
        "type": kind,
        "units": units,
        "amount": amount,
        "option_symbol": symbol,
    }


CALL = "NVDA  270115C00260000"


def test_a_call_sold_then_expiring_keeps_every_dollar():
    rows = {
        "IRA": [
            _act("2026-05-26", "SELL", -3, 2415.5, CALL),
            _act("2027-01-15", "OPTIONEXPIRATION", 3, 0.0, CALL),
        ]
    }
    income = summarize_option_income(rows)
    assert income.premium_collected == 2415.5
    assert income.net_premium == 2415.5
    assert income.expired == 1 and income.assigned == 0
    assert income.by_underlying["NVDA"]["contracts"] == 3


def test_selling_the_same_contract_twice_counts_the_whole_short():
    # The same call sold -3 and then -1 more: four short.
    rows = {
        "IRA": [
            _act("2026-05-26", "SELL", -3, 2415.5, CALL),
            _act("2026-05-26", "SELL", -1, 790.0, CALL),
        ]
    }
    [contract] = summarize_contracts(rows)
    assert contract.contracts == 4
    assert contract.outcome == "open"


def test_assignment_reports_the_shares_that_left():
    sym = "TSLA  260619C00380000"
    rows = {
        "IRA": [
            _act("2026-04-20", "SELL", -1, 950.0, sym),
            _act("2026-06-18", "OPTIONASSIGNMENT", 1, 0.0, sym),
        ]
    }
    income = summarize_option_income(rows)
    assert income.assigned == 1
    assert income.shares_called_away == 100
    assert income.by_underlying["TSLA"]["net_premium"] == 950.0
    assert income.assignments[0].strike == 380.0


def test_buying_a_call_is_never_premium_income():
    sym = "NFLX  260515C00095000"
    rows = {
        "Taxable": [
            _act("2026-04-21", "BUY", 20, -6000.0, sym),
            _act("2026-04-23", "SELL", -20, 4500.0, sym),
        ]
    }
    income = summarize_option_income(rows)
    assert income.contracts_sold == 0
    assert income.premium_collected == 0
    assert len(income.long_positions) == 1
    assert income.long_positions[0].net_premium == -1500.0


def test_the_same_contract_sold_first_is_a_short_even_when_bought_back():
    sym = "NFLX  260515C00094000"
    rows = {
        "Taxable": [
            _act("2026-04-21", "SELL", -20, 7000.0, sym),
            _act("2026-04-23", "BUY", 20, -5600.0, sym),
        ]
    }
    income = summarize_option_income(rows)
    assert income.net_premium == 1400.0
    assert income.bought_back == 1 and income.long_positions == []


def test_a_same_day_round_trip_is_not_income():
    # Open and close on one day: the ledger cannot say which came first,
    # and either way it is a trade, not premium earned on a holding.
    sym = "NFLX  260515P00090000"
    rows = {
        "Taxable": [
            _act("2026-04-21", "BUY", 5, -600.0, sym),
            _act("2026-04-21", "SELL", -5, 900.0, sym),
        ]
    }
    income = summarize_option_income(rows)
    assert income.contracts_sold == 0 and income.premium_collected == 0
    assert len(income.day_trades) == 1
    assert income.day_trades[0].net_premium == 300.0


def test_the_window_keeps_a_contract_whole():
    # Sold in May, assigned in September: one position, not two halves.
    sym = "TSLA  260619C00380000"
    rows = {
        "IRA": [
            _act("2026-04-20", "SELL", -1, 950.0, sym),
            _act("2026-06-18", "OPTIONASSIGNMENT", 1, 0.0, sym),
        ]
    }
    income = summarize_option_income(rows, start=date(2026, 4, 1), end=date(2026, 4, 30))
    # Only the sale falls in April, so the assignment is not yet known.
    assert income.assigned == 0 and income.net_premium == 950.0
    whole = summarize_option_income(rows, start=date(2026, 4, 1), end=date(2026, 6, 30))
    assert whole.assigned == 1


def test_share_trades_are_ignored():
    rows = {
        "Taxable": [{"trade_date": "2026-05-01", "type": "BUY", "units": 10, "amount": -1000.0}]
    }
    assert summarize_option_income(rows).contracts_sold == 0
