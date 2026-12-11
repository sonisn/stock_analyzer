"""Brokerage activity history, stored once and kept up to date.

Every daily email and rebalance used to download three years of SnapTrade
activity (twice per daily run), and anything older than that window
dropped out — an old purchase vanished from the tax lots, which skewed the
short/long-term split and first-in-first-out matching of sales. Now each
activity is stored once in `brokerage_activities` (compact: only the
fields the app reads), and a sync fetches just what is new since the last
stored date per account, with a small overlap for late-posting entries.

The first sync reaches back `FIRST_SYNC_YEARS`; the brokerage returns
whatever history it has. The history is small (a few hundred rows a year)
and is never pruned by age. If SnapTrade is unreachable, what is stored is
used. An activity the brokerage re-issues under a new id replaces its old
row instead of being stored twice (`_reissued`).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from datetime import date, timedelta
from typing import Any

from sqlmodel import func, select

from ..db.session import get_session
from ..db.tables import BrokerageActivity
from ..logging import get_logger

logger = get_logger(__name__)

FIRST_SYNC_YEARS = 10
OVERLAP_DAYS = 10

# One sync per database per process: the daily email reads activities for
# tax lots, cash flows and dividends in the same run. Behind a lock, so
# two threads can't both decide they are the first and each run a full
# ten-year SnapTrade fetch.
_synced: set[str] = set()
_sync_lock = threading.Lock()


def compact(activity: dict[str, Any]) -> dict[str, Any]:
    """The fields the app reads, in the shape its parsers expect."""
    from .brokerage import extract_ticker

    ticker = extract_ticker(activity)
    opt = activity.get("option_symbol")
    if isinstance(opt, dict):
        opt = {"id": opt.get("id"), "ticker": opt.get("ticker")}
    elif opt:
        opt = {"id": str(opt), "ticker": str(opt)}
    out = {
        k: activity.get(k)
        for k in ("id", "type", "trade_date", "settlement_date", "units", "price", "amount", "fee")
    }
    out["symbol"] = {"symbol": ticker} if ticker else None
    out["option_symbol"] = opt or None
    return out


def _key(row: dict[str, Any], account: str) -> str:
    if row.get("id"):
        return str(row["id"])
    raw = json.dumps([account, row], sort_keys=True, default=str)
    return "h:" + hashlib.sha1(raw.encode()).hexdigest()


def _day(row: dict[str, Any]) -> str | None:
    from .transactions import coerce_date

    d = coerce_date(row.get("trade_date") or row.get("settlement_date"))
    return d.isoformat() if d else None


def _signature(row: dict[str, Any]) -> tuple[Any, ...]:
    """A compact activity without its id: what happened, not what the
    brokerage calls it. Price is left out, since amount and units already
    pin it, and a re-issue may round it differently."""

    def num(value: Any) -> float | None:
        try:
            return round(float(value), 4)
        except TypeError, ValueError:
            return None

    return (
        _day(row),
        (row.get("type") or "").upper(),
        num(row.get("amount")),
        num(row.get("units")),
        (row.get("symbol") or {}).get("symbol"),
        (row.get("option_symbol") or {}).get("ticker"),
    )


Pools = dict[str, dict[tuple[Any, ...], list[BrokerageActivity]]]


def _reissued(
    stored: list[BrokerageActivity],
    fetched: dict[str, list[dict[str, Any]]],
    windows: dict[str, date],
) -> tuple[Pools, dict[str, str]]:
    """Stored rows that fetched activities may stand in for.

    SnapTrade re-issues activity ids when an account is re-linked, and
    may return the account under a new name, with every id new. Keyed by
    id alone, each activity would then be stored a second time and count
    twice: in tax lots, cash flows and implied plan contributions.

    Returns, per fetched account, its candidate rows keyed by `_signature`:
      - its own stored rows inside the window just fetched whose ids the
        brokerage no longer reports. A row it still reports keeps its
        place, so two genuinely identical trades stay two.
      - for an account with nothing stored yet, the rows of a stored
        account the fetch no longer returns, when at least half of those
        rows match what was fetched (a renamed account), except any whose
        id is still reported. Its rows left over then take the new name
        too: {old name: new name}.
    """
    keys = {_key(compact(r), a) for a, rows in fetched.items() for r in rows}
    by_account: dict[str, list[BrokerageActivity]] = {}
    for row in stored:
        by_account.setdefault(row.account, []).append(row)
    pools: Pools = {}

    def pool(account: str, row: BrokerageActivity) -> None:
        sig = _signature(json.loads(row.data))
        pools.setdefault(account, {}).setdefault(sig, []).append(row)

    for account in fetched:
        since = windows.get(account)
        for row in by_account.get(account, []):
            if since is not None and row.trade_date >= since.isoformat() and row.id not in keys:
                pool(account, row)

    renamed: dict[str, str] = {}
    gone = [a for a in by_account if a not in fetched]
    for account, rows in fetched.items():
        if account in by_account or not rows:
            continue
        sigs = Counter(_signature(compact(r)) for r in rows)
        best: tuple[int, str] | None = None
        for old in gone:
            if old in renamed:
                continue
            old_rows = by_account[old]
            hits = sum((Counter(_signature(json.loads(r.data)) for r in old_rows) & sigs).values())
            if hits >= 2 and 2 * hits >= len(old_rows) and (best is None or hits > best[0]):
                best = (hits, old)
        if best:
            renamed[best[1]] = account
            for row in by_account[best[1]]:
                if row.id not in keys:  # an id kept across the rename is just relabelled
                    pool(account, row)
    return pools, renamed


def store_activities(
    db_path: str,
    by_account: dict[str, list[dict[str, Any]]],
    *,
    windows: dict[str, date] | None = None,
) -> int:
    """Insert activities not stored yet; returns how many were added.

    With `windows` ({account: first day fetched}, as a sync passes), a row
    the brokerage re-issued under a new id replaces its stored copy. A
    stale copy whose activity is already stored under its current id is
    removed (see `_reissued`)."""
    added = replaced = removed = 0
    with get_session(db_path) as session:
        pools: Pools = {}
        renamed: dict[str, str] = {}
        if windows is not None:
            stored = list(session.exec(select(BrokerageActivity)).all())
            pools, renamed = _reissued(stored, by_account, windows)
        for account, rows in by_account.items():
            pool = pools.get(account, {})
            reported: set[tuple[Any, ...]] = set()
            for raw in rows:
                row = compact(raw)
                day = _day(row)
                if day is None:
                    continue
                reported.add(_signature(row))
                key = _key(row, account)
                if session.get(BrokerageActivity, key) is not None:
                    continue
                stale = pool.get(_signature(row))
                if stale:
                    session.delete(stale.pop())
                    replaced += 1
                else:
                    added += 1
                session.add(
                    BrokerageActivity(
                        id=key,
                        account=account,
                        trade_date=day,
                        type=(row.get("type") or "").upper(),
                        data=json.dumps(row, default=str, separators=(",", ":")),
                    )
                )
            # Copies left over of activities the brokerage reports under
            # another id that is already stored.
            for sig, left in pool.items():
                if sig in reported:
                    for row in left:
                        session.delete(row)
                        removed += 1
                    left.clear()
        session.flush()
        for old, new in renamed.items():
            for row in session.exec(
                select(BrokerageActivity).where(BrokerageActivity.account == old)
            ).all():
                row.account = new
                session.add(row)
    for old, new in renamed.items():
        logger.warning("Activity history: account %r is now %r", old, new)
    if replaced or removed:
        logger.warning(
            "Activity history: %d re-issued activit%s replaced, %d duplicate%s removed",
            replaced,
            "y" if replaced == 1 else "ies",
            removed,
            "" if removed == 1 else "s",
        )
    return added


def sync_activities(db_path: str, *, today: date | None = None) -> int:
    """Fetch activity newer than what is stored (per account) and store it."""
    from .transactions import live_activities_by_account

    today = today or date.today()
    with get_session(db_path) as session:
        latest = dict(
            session.exec(
                select(BrokerageActivity.account, func.max(BrokerageActivity.trade_date)).group_by(
                    BrokerageActivity.account
                )
            ).all()
        )
    # Each stored account resumes a little before its latest activity; an
    # account with nothing stored (first sync, or newly connected) gets the
    # full first-sync horizon.
    start = today - timedelta(days=FIRST_SYNC_YEARS * 365)
    since = {a: date.fromisoformat(d) - timedelta(days=OVERLAP_DAYS) for a, d in latest.items()}
    fetched = live_activities_by_account(start, today, since=since)
    windows = {account: since.get(account, start) for account in fetched}
    added = store_activities(db_path, fetched, windows=windows)
    logger.info(
        "Activity history: %d new activit%s stored (fetched since %s)",
        added,
        "y" if added == 1 else "ies",
        start,
    )
    return added


def ledger_activities(
    db_path: str, *, start: date | None = None
) -> dict[str, list[dict[str, Any]]]:
    """{account: activities since `start` (None = all)}, oldest first,
    after bringing the stored history up to date (once per process)."""
    with _sync_lock:
        if db_path not in _synced:
            try:
                sync_activities(db_path)
            except Exception as e:  # noqa: BLE001 — stored history still serves
                logger.warning("Activity sync failed (%s) — using stored history", e)
            _synced.add(db_path)
    query = select(BrokerageActivity).order_by(BrokerageActivity.trade_date)
    if start is not None:
        query = query.where(BrokerageActivity.trade_date >= start.isoformat())
    out: dict[str, list[dict[str, Any]]] = {}
    with get_session(db_path) as session:
        for row in session.exec(query):
            out.setdefault(row.account, []).append(json.loads(row.data))
    return out
