"""You cannot sell a share you have already promised to someone else.

A plan once proposed trimming shares that, all but a fraction of one,
were backing short calls. The obligations were fetched in that same run,
for the tax-loss harvester, and never reached the rebalancer.

Every holding, price and amount here is made up.
"""

from __future__ import annotations

from stock_analyzer.discover.options.sale_validation import (
    _requested_shares,
    covered_call_block,
    free_shares,
    validate_sales,
)
from stock_analyzer.schemas.rebalance import RebalanceAction, RebalanceActionType, RebalancePlan

# Short calls cover all but a fraction of a share of TSLA.
POSITIONS = {
    "TSLA": {"units": 300.42},
    "AVGO": {"units": 140.6},
    "GOOGL": {"units": 210.8},
    "LLY": {"units": 0.0},
}
OBLIGATIONS = {
    "TSLA": {
        "contracts": 3,
        "shares_committed": 300.0,
        "lowest_strike": 380.0,
        "next_expiry": "2027-03-19",
    },
    "AVGO": {"contracts": 1, "shares_committed": 100.0, "lowest_strike": 520.0},
    "GOOGL": {"contracts": 2, "shares_committed": 200.0, "lowest_strike": 300.0},
}


def _plan(*actions: tuple[RebalanceActionType, str, str]) -> RebalancePlan:
    return RebalancePlan(
        status="ACTION",
        aggressiveness_applied="balanced",
        actions=[RebalanceAction(action=a, ticker=t, sizing=s) for a, t, s in actions],
        full_text="…",
    )


def test_free_shares_subtracts_what_is_promised():
    assert free_shares("TSLA", POSITIONS, OBLIGATIONS) == 300.42 - 300.0
    assert free_shares("AVGO", POSITIONS, OBLIGATIONS) == 140.6 - 100.0
    # No obligation at all: everything is free.
    assert free_shares("LLY", POSITIONS, OBLIGATIONS) == 0.0
    # A ticker that isn't held can't be reasoned about.
    assert free_shares("NVDA", POSITIONS, OBLIGATIONS) is None


def test_a_trim_of_promised_shares_is_refused():
    plan, warnings = validate_sales(
        _plan(("TRIM", "TSLA", "25% — 75 shares (~$27,000) in Traditional IRA")),
        positions=POSITIONS,
        obligations=OBLIGATIONS,
    )
    assert plan.actions == []
    assert len(warnings) == 1
    w = warnings[0]
    assert "only 0.42 are free" in w
    assert "3 short call(s)" in w and "$380.00" in w and "2027-03-19" in w
    assert "Buy the call back first" in w


def test_a_sale_inside_the_free_shares_survives():
    """AVGO's 40-share stub sits under its 40.6 free, so it stands."""
    plan, warnings = validate_sales(
        _plan(("TRIM", "AVGO", "40 shares — stub consolidation (~$14,000)")),
        positions=POSITIONS,
        obligations=OBLIGATIONS,
    )
    assert [a.ticker for a in plan.actions] == ["AVGO"]
    assert warnings == []


def test_buys_and_unencumbered_tickers_are_untouched():
    plan, warnings = validate_sales(
        _plan(
            ("BUY", "LLY", "~$12,000"),
            ("ADD", "GOOGL", "~$9,000 (35 shares)"),
            ("WRITE_CALL", "TSLA", "1 contract"),
        ),
        positions=POSITIONS,
        obligations=OBLIGATIONS,
    )
    assert len(plan.actions) == 3
    assert warnings == []


def test_an_unreadable_sizing_is_flagged_not_deleted():
    """Never silently drop a sale that merely failed to parse."""
    plan, warnings = validate_sales(
        _plan(("TRIM", "TSLA", "a meaningful amount")),
        positions=POSITIONS,
        obligations=OBLIGATIONS,
    )
    assert [a.ticker for a in plan.actions] == ["TSLA"]
    assert "could not be read as a share count" in warnings[0]
    assert "0.42 of 300.42" in warnings[0]


def test_sizing_forms_that_must_be_understood():
    assert _requested_shares("25% — 75 shares", 300.42) == 75.0
    assert _requested_shares("1,200 units", 5000.0) == 1200.0
    assert _requested_shares("25%", 200.0) == 50.0
    assert _requested_shares("full position", 300.42) == 300.42
    assert _requested_shares("~$27,000", 300.42) is None


def test_no_obligations_means_no_interference():
    plan = _plan(("TRIM", "TSLA", "75 shares"))
    out, warnings = validate_sales(plan, positions=POSITIONS, obligations={})
    assert out is plan
    assert warnings == []


def test_the_prompt_says_what_is_free():
    block = covered_call_block(POSITIONS, OBLIGATIONS)
    assert "TSLA: 300.42 held, 300 promised to 3 short call(s) at $380.00" in block
    assert "0.42 share(s) are free to sell" in block
    assert "turns that call naked" in block
    assert covered_call_block(POSITIONS, {}) == ""


# The TSLA trim is dropped, and the NVDA add it was funding still asks
# for about twice the cash in the IRA.
FUNDED_POSITIONS = {
    "TSLA": {"units": 300.42, "value": 300.42 * 420.0},
    "OKLO": {"units": 4.0, "value": 4 * 52.5},
}
FUNDED_CASH = {"Traditional IRA": 18_250.0, "HSA": 45.0, "Brokerage": 5.0}
FUNDED_PLAN = (
    ("TRIM", "TSLA", "25% — 75 shares (~$31,500) in Traditional IRA"),
    ("TRIM", "OKLO", "25% — 1 share (~$52) in Traditional IRA"),
    (
        "ADD",
        "NVDA",
        "~$35,000 less the TSLA call buy-to-close debit (~180-185 shares) in Traditional IRA",
    ),
)


def _funded(*actions, cash=FUNDED_CASH):
    plan = _plan(*actions).model_copy(update={"summary": "Trim TSLA, redeploy into NVDA."})
    return validate_sales(
        plan, positions=FUNDED_POSITIONS, obligations=OBLIGATIONS, account_cash=cash
    )


def test_a_buy_funded_by_a_dropped_sale_shrinks_to_the_cash_there():
    plan, warnings = _funded(*FUNDED_PLAN)
    assert [a.ticker for a in plan.actions] == ["OKLO", "NVDA"]
    nvda = plan.actions[1].sizing
    # $18,250 cash + ~$52 from the OKLO share, rounded down to $100.
    assert nvda.startswith("~$18,300 in Traditional IRA")
    assert "TSLA trim it counted on was dropped" in nvda
    assert any("NVDA: ADD cut from ~$35,000 to ~$18,300" in w for w in warnings)
    # Neither the summary nor the plan text still reads as the old trade.
    assert plan.summary.startswith("Changed after planning:")
    assert plan.summary.endswith("Original plan: Trim TSLA, redeploy into NVDA.")
    assert plan.full_text.startswith("ADJUSTED AFTER PLANNING\n- TSLA: dropped TRIM")


def test_a_buy_the_cash_already_covers_is_left_alone():
    plan, warnings = _funded(FUNDED_PLAN[0], ("ADD", "NVDA", "~$15,000 in Traditional IRA"))
    assert plan.actions[0].sizing == "~$15,000 in Traditional IRA"
    assert len(warnings) == 1  # just the dropped trim


def test_a_buy_with_no_cash_left_is_dropped():
    plan, warnings = _funded(FUNDED_PLAN[0], ("BUY", "LLY", "~$5,000 in HSA"), cash={"HSA": 45.0})
    assert plan.actions == []
    assert any("LLY: dropped BUY of ~$5,000" in w for w in warnings)


def test_buys_split_the_cash_in_proportion_and_unnamed_ones_use_the_total():
    plan, _ = _funded(
        FUNDED_PLAN[0],
        ("BUY", "LLY", "~$30,000"),
        ("ADD", "NVDA", "~$10,000"),
        cash={"Traditional IRA": 20_000.0},
    )
    assert [a.sizing.split(" in ")[0] for a in plan.actions] == ["~$15,000", "~$5,000"]


def test_buys_are_untouched_when_no_sale_was_dropped_or_cash_is_unknown():
    over = ("ADD", "NVDA", "~$90,000 in Traditional IRA")
    plan, warnings = _funded(over)
    assert plan.actions[0].sizing == over[2] and warnings == []
    plan, warnings = _funded(FUNDED_PLAN[0], over, cash=None)
    assert plan.actions[0].sizing == over[2] and len(warnings) == 1
