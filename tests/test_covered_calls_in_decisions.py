"""Sale decisions when the shares are already promised.

A dozen short calls were once open in one account, three positions were
fully committed, and nothing outside the rebalancer knew. The holdings,
strikes and dates here are made up.
"""

from __future__ import annotations

from typing import Any

from stock_analyzer.reporting.decisions import (
    assignment_items,
    covered_call_clause,
    decision_items,
    suggestion_rows,
)
from stock_analyzer.reporting.health import build_portfolio_health
from stock_analyzer.reporting.weekly_sections import render_covered_calls_html

HOLDINGS = {"Traditional IRA": [{"ticker": "NVDA", "units": 301, "price": 210.0}]}

CALLS: dict[str, Any] = {
    "NVDA": {
        "contracts": 3,
        "shares_committed": 300.0,
        "by_account": {"Traditional IRA": 3},
        "legs": [
            {"account": "Traditional IRA", "contracts": 3, "strike": 260.0, "expiry": "2027-01-15"}
        ],
        "next_expiry": "2027-01-15",
        "lowest_strike": 260.0,
    }
}


def _health(**kwargs):
    return build_portfolio_health(HOLDINGS, covered_calls=CALLS, **kwargs)


def test_the_clause_says_what_selling_would_take():
    clause = covered_call_clause(_health(), "NVDA")
    assert "3 covered call(s)" in clause
    assert "300 shares" in clause and "100% of the position" in clause
    assert "$260" in clause and "2027-01-15" in clause
    assert "buying those back" in clause


def test_a_holding_with_no_calls_gets_no_clause():
    assert covered_call_clause(_health(), "AMD") == ""
    assert covered_call_clause(build_portfolio_health(HOLDINGS), "NVDA") == ""


def test_a_broken_thesis_sale_carries_the_clause():
    health = _health(
        held_thesis_checks=lambda held: [
            {
                "ticker": "NVDA",
                "status": "BROKEN",
                "return_pct": -32.0,
                "signals": [{"text": "estimates cut", "severity": "warning"}],
            }
        ]
    )
    broken = next(i for i in decision_items(health) if i["label"] == "BROKEN")
    assert "covered call(s)" in broken["text"]


def test_a_drawdown_review_carries_it_too():
    health = build_portfolio_health(
        {
            "Traditional IRA": [
                {"ticker": "NVDA", "units": 301, "price": 210.0, "average_purchase_price": 400.0}
            ]
        },
        covered_calls=CALLS,
    )
    drawdown = next(i for i in decision_items(health) if i["label"] == "DRAWDOWN")
    assert "covered call(s)" in drawdown["text"]


def test_assignment_is_flagged_only_when_the_strike_is_close():
    # NVDA at $210 against a $260 strike is 24% away: not yet.
    assert assignment_items(_health()) == []

    near = {
        **CALLS,
        "TSLA": {
            **CALLS["NVDA"],
            "lowest_strike": 390.0,
            "shares_committed": 300.0,
            "contracts": 3,
        },
    }
    health = build_portfolio_health(
        {"IRA": [{"ticker": "TSLA", "units": 300, "price": 364.27}]}, covered_calls=near
    )
    items = assignment_items(health)
    assert len(items) == 1 and items[0]["ticker"] == "TSLA"
    assert "7% below" in items[0]["text"] and "300 shares" in items[0]["text"]
    assert "Roll the call" in items[0]["text"]


def test_a_position_already_above_its_strike_is_not_a_warning():
    # Past the strike it is not a risk to watch, it is done.
    above = {"X": {**CALLS["NVDA"], "lowest_strike": 100.0}}
    health = build_portfolio_health(
        {"IRA": [{"ticker": "X", "units": 400, "price": 150.0}]}, covered_calls=above
    )
    assert assignment_items(health) == []


def test_the_assignment_warning_is_graded_as_a_review_not_a_trade():
    near = {"TSLA": {**CALLS["NVDA"], "lowest_strike": 390.0, "shares_committed": 300.0}}
    health = build_portfolio_health(
        {"IRA": [{"ticker": "TSLA", "units": 300, "price": 364.27}]}, covered_calls=near
    )
    rows = suggestion_rows(health, today="2026-09-20")
    assert [r["action"] for r in rows] == ["REVIEW"]


def test_the_email_shows_what_is_promised():
    html = render_covered_calls_html(_health())
    assert "Covered calls written" in html
    assert "300 (100%)" in html and "$260" in html and "2027-01-15" in html
    assert "+24%" in html  # distance to the strike


def test_no_calls_means_no_section():
    assert render_covered_calls_html(build_portfolio_health(HOLDINGS)) == ""


# --- where new money would unlock another call -----------------------------------


def test_headroom_is_measured_per_account():
    # 70 uncovered shares in one account and 70 in another are not a
    # contract: a call is written against shares in one place.
    from stock_analyzer.reporting.decisions import call_headroom

    health = build_portfolio_health(
        {
            "Traditional IRA": [{"ticker": "AVGO", "units": 70, "price": 350.0}],
            "Brokerage Individual": [{"ticker": "AVGO", "units": 70, "price": 350.0}],
        }
    )
    rows = {r["account"]: r for r in call_headroom(health)}
    assert rows["Traditional IRA"]["writable_contracts"] == 0
    assert rows["Traditional IRA"]["shares_to_next_lot"] == 30


def test_shares_already_promised_do_not_count_as_headroom():
    # 140 shares, one call written, 40 free.
    health = build_portfolio_health(
        {"Traditional IRA": [{"ticker": "AVGO", "units": 140, "price": 350.0}]},
        covered_calls={
            "AVGO": {
                "contracts": 1,
                "shares_committed": 100.0,
                "by_account": {"Traditional IRA": 1},
                "legs": [],
                "next_expiry": "2027-01-15",
                "lowest_strike": 520.0,
            }
        },
    )
    from stock_analyzer.reporting.decisions import call_headroom, headroom_clause

    [row] = call_headroom(health)
    assert row["uncovered"] == 40
    assert row["writable_contracts"] == 0 and row["shares_to_next_lot"] == 60
    clause = headroom_clause(health, "AVGO")
    assert "60 more shares" in clause and "Traditional IRA" in clause
    assert "21,000" in clause  # 60 x $350


def test_a_full_uncovered_lot_can_be_written_today():
    from stock_analyzer.reporting.decisions import call_headroom, headroom_clause

    health = build_portfolio_health(
        {"Brokerage Individual": [{"ticker": "MRVL", "units": 230, "price": 100.0}]}
    )
    [row] = call_headroom(health)
    assert row["writable_contracts"] == 2 and row["uncovered"] == 230
    assert "enough to write 2 more call(s)" in headroom_clause(health, "MRVL")

    item = next(i for i in decision_items(health) if i["label"] == "CALL HEADROOM")
    assert "230 MRVL shares" in item["text"] and item["priority"] == 4


def test_a_fully_covered_position_has_no_headroom():
    from stock_analyzer.reporting.decisions import call_headroom, headroom_clause

    health = _health()  # NVDA 301 shares, 300 promised
    [row] = call_headroom(health)
    assert row["uncovered"] == 301 - 300
    assert row["writable_contracts"] == 0
    # 99 short of another lot, so it is still worth naming
    assert "99 more shares" in headroom_clause(health, "NVDA")


def test_an_add_on_idea_names_what_it_would_unlock():
    health = build_portfolio_health(
        {"Brokerage Individual": [{"ticker": "ARM", "units": 60, "price": 150.0}]},
        add_on=lambda **kwargs: [{"ticker": "ARM", "off_high_pct": -22.0}],
    )
    item = next(i for i in decision_items(health) if i["label"] == "ADD ON DIP")
    assert "40 more shares" in item["text"]
    assert "covered call" in item["text"]


def test_an_unapproved_account_is_a_blocked_opportunity_not_a_silent_one():
    # An HSA with uncovered shares cannot trade options until a form is
    # filed. Saying nothing would read as "nothing to do here".
    from stock_analyzer.reporting.decisions import blocked_headroom, call_headroom, headroom_clause

    health = build_portfolio_health(
        {
            "HSA Brokerage ...901": [{"ticker": "BE", "units": 70, "price": 250.0}],
            "Traditional IRA": [{"ticker": "BE", "units": 300, "price": 250.0}],
        },
        options_accounts=("Traditional IRA",),
    )
    rows = {r["account"]: r for r in call_headroom(health)}
    assert rows["HSA Brokerage ...901"]["options_approved"] is False
    assert rows["Traditional IRA"]["options_approved"] is True

    # The add-on clause only names accounts that could act on it.
    assert "Traditional IRA" in headroom_clause(health, "BE")
    assert "HSA" not in headroom_clause(health, "BE")

    [blocked] = blocked_headroom(health)
    assert "not approved for options" in blocked["text"]
    assert "30 shares" in blocked["text"] and "options application" in blocked["text"]

    item = next(i for i in decision_items(health) if i["label"] == "OPTIONS NOT APPROVED")
    assert item["priority"] == 4


def test_a_writable_lot_in_an_unapproved_account_is_not_offered_as_income():
    from stock_analyzer.reporting.decisions import blocked_headroom

    health = build_portfolio_health(
        {"HSA Brokerage ...901": [{"ticker": "BE", "units": 200, "price": 250.0}]},
        options_accounts=("Traditional IRA",),
    )
    assert [i for i in decision_items(health) if i["label"] == "CALL HEADROOM"] == []
    [blocked] = blocked_headroom(health)
    assert "2 contract(s) could be written" in blocked["text"]


def test_one_line_per_account_not_per_holding():
    from stock_analyzer.reporting.decisions import blocked_headroom

    health = build_portfolio_health(
        {
            "HSA Brokerage ...901": [
                {"ticker": "BE", "units": 70, "price": 250.0},
                {"ticker": "OKLO", "units": 50, "price": 40.0},
            ]
        },
        options_accounts=("Traditional IRA",),
    )
    assert len(blocked_headroom(health)) == 1  # one form to file, one line


def test_no_allowlist_means_every_account_is_approved():
    from stock_analyzer.reporting.decisions import blocked_headroom, call_headroom

    health = build_portfolio_health(
        {"HSA Brokerage ...901": [{"ticker": "BE", "units": 70, "price": 250.0}]}
    )
    assert call_headroom(health)[0]["options_approved"] is True
    assert blocked_headroom(health) == []


# --- what the market is rewarding --------------------------------------------------


ROTATION = {
    "lookback_months": 6,
    # Fractions, the way fetch_sector_returns actually returns them —
    # the first version of this fixture used percents and let a renderer
    # that printed "+0.2%" for a sector up a fifth pass.
    "returns_by_sector": {
        "Technology": 0.214,
        "Healthcare": 0.128,
        "Financial Services": 0.096,
        "Industrials": 0.041,
        "Utilities": -0.062,
    },
    "leaders": ["Technology", "Healthcare", "Financial Services"],
    "laggards": ["Utilities", "Communication Services", "Consumer Cyclical"],
}


def test_the_email_shows_leaders_laggards_and_where_you_sit():
    from stock_analyzer.reporting.health import build_portfolio_health
    from stock_analyzer.reporting.weekly_sections import render_sector_rotation_html

    health = build_portfolio_health(
        {"IRA": [{"ticker": "NVDA", "units": 10, "price": 222.27}]},
        sector_rotation=ROTATION,
        sector_of=lambda tickers: {"NVDA": "Technology"},
    )
    html = render_sector_rotation_html(health)
    assert "Sector rotation (6 months)" in html
    # ordered by return, best first
    assert html.index("Technology") < html.index("Healthcare") < html.index("Utilities")
    assert "+21.4%" in html and "-6.2%" in html
    assert "leading" in html and "lagging" in html
    # the sector actually held is marked
    tech_row = html[html.index("Technology") : html.index("Healthcare")]
    assert "yes" in tech_row
    utilities_row = html[html.index("Utilities") :]
    assert "yes" not in utilities_row


def test_no_rotation_data_renders_nothing():
    from stock_analyzer.reporting.health import build_portfolio_health
    from stock_analyzer.reporting.weekly_sections import render_sector_rotation_html

    assert render_sector_rotation_html(build_portfolio_health({})) == ""


def test_a_cash_sweep_is_never_covered_call_headroom():
    # SPAXX held 20,846 "shares" at $1.00 and was offered as 208
    # writable contracts. The quote type catches it, but only when a
    # caller passes one — the quarterly review does not.
    from stock_analyzer.data.positions import is_cash_like
    from stock_analyzer.reporting.decisions import call_headroom
    from stock_analyzer.reporting.health import build_portfolio_health

    health = build_portfolio_health(
        {
            "Traditional IRA": [
                {"ticker": "SPAXX", "units": 20846, "price": 1.0},
                {"ticker": "NVDA", "units": 401, "price": 222.27},
            ]
        }
    )
    assert [r["ticker"] for r in call_headroom(health)] == ["NVDA"]

    # by name, and by a NAV pinned to a dollar for one not on the list
    assert is_cash_like("SPAXX", 1.0) and is_cash_like("FDRXX", None)
    assert is_cash_like("XXXXX", 0.999)
    assert not is_cash_like("NVDA", 222.27)
    assert not is_cash_like("SOFI", None)
