"""Positions and cash from the brokerage rows: units/cost/value per ticker
across accounts, each account's slice (with its tax treatment), and cash
net of a sweep fund the broker also lists as a holding. Used by the
rebalance, the weekly email, the evening snapshot and the tax planner."""

from __future__ import annotations

from typing import Any


def build_position_splits(
    holdings: dict[str, list[dict[str, Any]]],
    account_meta: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Preserve per-account splits AND aggregate totals per ticker.

    Returns dict keyed by ticker with both views — the aggregated total
    (so existing code that reads holdings_positions still works) PLUS a
    list of per-account splits so the reviewer + rebalancer can reason
    about which slice of a position is in a tax-advantaged account
    (zero-tax trim) vs taxable (real tax cost):

      {
        "AAPL": {
          "total_units": 100, "total_cost": 12000, "avg_buy_price": 120,
          "splits": [
            {"account": "Fidelity Brokerage", "tax_status": "taxable",
             "units": 60, "avg_buy_price": 116.67, "cost_basis": 7000},
            {"account": "Fidelity IRA", "tax_status": "tax_advantaged",
             "units": 40, "avg_buy_price": 125.00, "cost_basis": 5000},
          ],
          "has_tax_advantaged": True,
          "has_taxable": True,
          "tax_advantaged_units": 40, "taxable_units": 60,
        },
      }
    """
    raw: dict[str, list[dict[str, Any]]] = {}
    for account_name, items in holdings.items():
        meta = account_meta.get(account_name) or {}
        tax_status = meta.get("tax_status") or "taxable"
        for h in items:
            ticker = h.get("ticker")
            units = h.get("units") or 0
            avg = h.get("average_purchase_price") or 0
            if not ticker or not units:
                continue
            raw.setdefault(ticker, []).append(
                {
                    "account": account_name,
                    "tax_status": tax_status,
                    "units": float(units),
                    "avg_buy_price": float(avg),
                    "cost_basis": float(units) * float(avg),
                }
            )

    out: dict[str, dict[str, Any]] = {}
    for ticker, splits in raw.items():
        total_units = sum(s["units"] for s in splits)
        total_cost = sum(s["cost_basis"] for s in splits)
        if not total_units:
            continue
        ta_units = sum(s["units"] for s in splits if s["tax_status"] == "tax_advantaged")
        tx_units = sum(s["units"] for s in splits if s["tax_status"] == "taxable")
        out[ticker] = {
            "total_units": total_units,
            "total_cost": total_cost,
            "avg_buy_price": total_cost / total_units if total_units else 0,
            "splits": splits,
            "has_tax_advantaged": ta_units > 0,
            "has_taxable": tx_units > 0,
            "tax_advantaged_units": ta_units,
            "taxable_units": tx_units,
        }
    return out


# Money-market funds hold a $1.00 net asset value by design, so a cash
# sweep reads as tens of thousands of "shares". SPAXX offered 208 covered
# call contracts before this: the quote type would have caught it, but
# only when a caller happened to pass one, and the quarterly review does
# not. A price pinned to a dollar is the fact itself.
_CASH_LIKE_SYMBOLS = frozenset(
    {"SPAXX", "FDRXX", "SPRXX", "FZFXX", "VMFXX", "VMRXX", "SWVXX", "SNVXX", "SNSXX"}
)


_CASH_NAV_TOLERANCE = 0.02


def is_cash_like(ticker: str, price: float | None) -> bool:
    """A cash sweep or money-market fund rather than a tradable equity."""
    if str(ticker or "").upper() in _CASH_LIKE_SYMBOLS:
        return True
    try:
        value = float(price) if price is not None else None
    except TypeError, ValueError:
        return False
    return value is not None and abs(value - 1.0) <= _CASH_NAV_TOLERANCE


def cash_net_of_sweep(
    holdings: dict[str, list[dict[str, Any]]],
    cash: dict[str, float],
) -> dict[str, float]:
    """Each account's cash, less a sweep fund the broker ALSO lists as a
    position.

    Fidelity reports its core money-market position (SPAXX) both as a
    holding and as the account's cash balance, so holdings + cash counted
    it twice — $20,846 on 2026-09-25, 4% of the portfolio. When the cash
    balance covers the cash-like positions, they are the same dollars and
    the cash side is reduced; a broker whose cash is a separate, smaller
    balance is left alone.
    """
    out: dict[str, float] = {}
    for account, amount in cash.items():
        sweep = sum(
            float(h.get("units") or 0) * float(h.get("price") or 0)
            for h in holdings.get(account, [])
            if is_cash_like(str(h.get("ticker") or ""), h.get("price"))
        )
        amount = float(amount)
        out[account] = round(amount - sweep, 2) if sweep > 0 and amount >= sweep - 1.0 else amount
    return out


def aggregate_positions(
    holdings: dict[str, list[dict[str, Any]]],
    prices: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """{ticker: units, cost, value} across accounts, from brokerage rows.

    `prices` (data/pricing.py) values every account's slice of a ticker at
    the same price; without it each account's own — possibly stale — price
    is used, which is how one holding ended up worth two different amounts
    in the same email.
    """
    prices = prices or {}
    out: dict[str, dict[str, float]] = {}
    for items in holdings.values():
        for h in items:
            ticker = h.get("ticker")
            units = float(h.get("units") or 0)
            if not ticker or not units:
                continue
            price = prices.get(str(ticker).upper()) or float(h.get("price") or 0)
            row = out.setdefault(ticker, {"units": 0.0, "cost": 0.0, "value": 0.0})
            row["units"] += units
            row["cost"] += units * float(h.get("average_purchase_price") or 0)
            row["value"] += units * price
    return out
