"""Held, valued and taxed — but not analysed, and not writable.

A revoked CUSIP and a money-market sweep are real positions. They have no
price, no fundamentals and no news, so asking an LLM about them buys a
paragraph saying so, and offering to write calls on them is nonsense. The
daily email learned this; the rebalance path had not.
"""

from __future__ import annotations

from stock_analyzer.data.brokerage import is_listed_symbol
from stock_analyzer.data.positions import is_cash_like

# Shaped as a broker reports them; the identifiers are made up.
DEAD_CUSIP = "123456789"
PLAN_FUND = "ACMEPF"


def test_what_counts_as_unwritable():
    assert not is_listed_symbol(DEAD_CUSIP)
    assert not is_listed_symbol(PLAN_FUND, "other")
    assert is_listed_symbol("NVDA")
    assert is_cash_like("SPAXX", 1.0)
    assert is_cash_like("VMFXX", None)
    assert not is_cash_like("NVDA", 222.27)


def test_round_lot_coverage_excludes_sweeps_and_dead_listings():
    """A sweep offered 120 round lots and a revoked CUSIP offered five more."""
    from stock_analyzer.discover.options.rebalance_cc import writable_positions

    positions = {
        "NVDA": {"units": 350.5},
        "SPAXX": {"units": 12000.0},
        DEAD_CUSIP: {"units": 500.0},
        PLAN_FUND: {"units": 25.5},
    }
    spots = {"NVDA": 222.27, "SPAXX": 1.0, DEAD_CUSIP: 0.0, PLAN_FUND: 0.0}
    assert sorted(writable_positions(positions, spots)) == ["NVDA"]
    # A plan fund can be a plain-looking six-letter symbol, so the ticker pattern
    # alone lets it through — it is the missing price that stops it.
    assert is_listed_symbol(PLAN_FUND)
    assert writable_positions({PLAN_FUND: {"units": 25.5}}, {PLAN_FUND: 0.0}) == {}
    assert "AMD" in writable_positions({"AMD": {"units": 31.0}}, {"AMD": 162.0})


def test_only_analyzable_holdings_are_sent_to_the_reviewer():
    """The filter existed in state as `holdings_tickers` and the reviewer
    read the unfiltered `holdings_positions` right past it."""
    import inspect

    from stock_analyzer.cli.rebalance import RebalancePipeline

    source = inspect.getsource(RebalancePipeline.step_review_holdings)
    assert "holdings_tickers" in source, (
        "step_review_holdings must review only the analyzable tickers, or a "
        "revoked CUSIP costs an LLM call to say it has no data"
    )
    assert 'positions=self.state["holdings_positions"],' not in source
