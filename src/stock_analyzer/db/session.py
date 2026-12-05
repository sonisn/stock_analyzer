"""SQLAlchemy engine + Session contextmanager for the SQLite analytics DB.

A connect-time event listener turns on PRAGMA foreign_keys=ON for every
sqlite connection (SQLAlchemy disables it by default; the legacy
raw-sqlite code enabled it explicitly).

_apply_legacy_migrations runs the same idempotent ALTER TABLEs that
discover/persistence.py used, so old local DBs created before the kind /
rebalance_text / dashboard_data columns existed still migrate forward.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from sqlalchemy import TextClause, event
from sqlalchemy.engine import CursorResult, Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session as OrmSession
from sqlmodel import Session, SQLModel, create_engine

# Import tables module so SQLModel.metadata is populated before create_all().
from . import tables as _tables  # noqa: F401


@event.listens_for(Engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_conn, _connection_record):
    """Mirror the PRAGMA foreign_keys=ON the legacy raw-sqlite code set.

    Also WAL mode and a busy timeout: the daily email writes from several
    ticker threads through one engine, and in the default rollback-journal
    mode a writer locks out readers and a second writer fails at once with
    "database is locked" instead of waiting its turn."""
    try:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=10000")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()
    except Exception:
        # If the DBAPI doesn't support PRAGMA (i.e. not sqlite), ignore.
        pass


# Verbatim copy of _MIGRATIONS from discover/persistence.py.
# Order: create_all() is a no-op on existing tables, then these ALTERs
# forward-migrate older local DBs.
_LEGACY_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("runs", "ALTER TABLE runs ADD COLUMN kind TEXT NOT NULL DEFAULT 'discover'"),
    ("run_outputs", "ALTER TABLE run_outputs ADD COLUMN rebalance_text TEXT"),
    ("run_outputs", "ALTER TABLE run_outputs ADD COLUMN dashboard_data TEXT"),
    # Forecast columns for calibration scoring. Pre-existing picks keep NULL
    # and are simply excluded from calibration stats — there is no way to
    # recover a conviction or a probability that was never written down.
    ("picks", "ALTER TABLE picks ADD COLUMN conviction INTEGER"),
    ("picks", "ALTER TABLE picks ADD COLUMN ev_pct REAL"),
    ("picks", "ALTER TABLE picks ADD COLUMN entry_price REAL"),
    ("picks", "ALTER TABLE picks ADD COLUMN time_horizon TEXT"),
    # Ranker consensus provenance (multi-provider consensus rounds). NULL
    # on picks from single-round runs, which have no agreement signal.
    ("picks", "ALTER TABLE picks ADD COLUMN agreement_ratio REAL"),
    ("picks", "ALTER TABLE picks ADD COLUMN voting_providers TEXT"),
    # Headlines already shown per stock, added after stock_views shipped.
    ("stock_views", "ALTER TABLE stock_views ADD COLUMN shown_links TEXT"),
    ("stock_views", "ALTER TABLE stock_views ADD COLUMN news_on TEXT"),
    # Which accounts a snapshot's total covered, so connecting an account
    # is read as money arriving rather than as performance.
    ("portfolio_snapshots", "ALTER TABLE portfolio_snapshots ADD COLUMN accounts TEXT"),
    # IBD-style history rebuilt from stored bars rather than recorded live.
    ("ibd_history", "ALTER TABLE ibd_history ADD COLUMN backfilled BOOLEAN NOT NULL DEFAULT 0"),
    # Where the EPS Rating's figures came from once Yahoo filled SEC gaps.
    ("ibd_ratings", "ALTER TABLE ibd_ratings ADD COLUMN eps_source TEXT"),
    ("ibd_signals", "ALTER TABLE ibd_signals ADD COLUMN backfilled BOOLEAN NOT NULL DEFAULT 0"),
    # How much a 10-K's risk factors changed from last year (data/text_change).
    ("filing_facts", "ALTER TABLE filing_facts ADD COLUMN risk_kept REAL"),
    ("filing_facts", "ALTER TABLE filing_facts ADD COLUMN risk_cosine REAL"),
    # The event watch's direction, materiality and other outlets (2026-11-28).
    ("watch_news", "ALTER TABLE watch_news ADD COLUMN direction TEXT NOT NULL DEFAULT ''"),
    ("watch_news", "ALTER TABLE watch_news ADD COLUMN materiality INTEGER NOT NULL DEFAULT 0"),
    ("watch_news", "ALTER TABLE watch_news ADD COLUMN also_sources TEXT NOT NULL DEFAULT ''"),
    # Story labels, so a running story's follow-ups are condensed (2026-12-05).
    ("watch_news", "ALTER TABLE watch_news ADD COLUMN story TEXT NOT NULL DEFAULT ''"),
    ("watch_news", "ALTER TABLE watch_news ADD COLUMN followup BOOLEAN NOT NULL DEFAULT 0"),
)


def _apply_legacy_migrations(engine: Engine) -> None:
    """Idempotent ALTERs. Swallow 'duplicate column' (already migrated)."""
    with engine.begin() as conn:
        for _table, ddl in _LEGACY_MIGRATIONS:
            try:
                conn.exec_driver_sql(ddl)
            except OperationalError as e:
                if "duplicate column" not in str(e).lower():
                    raise


def _expanded_path(path: str) -> Path:
    return Path(os.path.expanduser(path))


# One engine per database file, built once. Schema creation used to run on
# every session open, which cost a has-table check plus 11 ALTERs per call
# and — with the daily email opening sessions from five ticker threads —
# raced on a fresh database: two threads both saw no `runs` table and both
# issued CREATE TABLE, and the loser got "table runs already exists".
_engines: dict[str, Engine] = {}
_engine_lock = threading.Lock()


def _build_engine(db_path: str) -> Engine:
    p = _expanded_path(db_path)
    key = str(p)
    with _engine_lock:
        engine = _engines.get(key)
        if engine is None:
            p.parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(
                f"sqlite:///{p}",
                echo=False,
                # Pooled connections are handed to whichever thread asks,
                # so the DBAPI's same-thread assertion has to come off.
                connect_args={"check_same_thread": False},
            )
            SQLModel.metadata.create_all(engine)
            _apply_legacy_migrations(engine)
            _engines[key] = engine
    return engine


def reset_engines() -> None:
    """Drop the cached engines (tests that recreate a database file)."""
    with _engine_lock:
        for engine in _engines.values():
            engine.dispose()
        _engines.clear()


@contextmanager
def get_session(db_path: str) -> Iterator[Session]:
    """Open a Session against the SQLite analytics DB.

    The schema is created and migrated once per database file (see
    `_build_engine`); the caller's block then executes inside a Session
    that auto-commits on success and rolls back on exception.
    """
    engine = _build_engine(db_path)
    with Session(engine) as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


def exec_sql(
    session: Session, statement: TextClause, params: Mapping[str, Any] | None = None
) -> CursorResult[Any]:
    """Run a raw `text()` statement in the session's transaction.

    `session.exec(text(...))` works at runtime, but sqlmodel's overloads only
    admit select/update/delete objects, and its `session.execute` warns that
    it is deprecated. This calls SQLAlchemy's own `Session.execute`, which is
    what both end up in: same transaction, same autoflush."""
    return cast(CursorResult[Any], OrmSession.execute(session, statement, params))


__all__ = ["exec_sql", "get_session", "reset_engines"]
