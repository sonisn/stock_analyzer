"""Backfill realized forward returns for every screened candidate in the DB.

Each (run, ticker) gets one `candidate_outcomes` row per horizon once the
window has closed: entry at the first close after the run (the pipeline
runs intraday), exit `horizon` trading days later, minus SPY over the same
bars — the same label definition the training set uses, so the stored
candidates can be scored with the same yardstick as the backtest.

A window in which the price multiplies overnight (data/frames.suspect_rise)
is left unlabelled: that is a split Yahoo never recorded or a ticker that
changed hands, and one such label moves an average more than a hundred
real ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime

import numpy as np
import polars as pl
from sqlalchemy import text

from ..data import bar_store
from ..data.frames import DATE, SUSPECT_DAY_RISE, suspect_rise
from ..db.session import exec_sql, get_session
from ..db.tables import CandidateOutcome
from ..logging import get_logger
from .dataset import HORIZONS, PricePanel, download_panel

logger = get_logger(__name__)

_PENDING_SCHEMA = {
    "run_id": pl.Int64,
    "ticker": pl.String,
    "run_date": pl.Date,
    "horizon": pl.Int64,
}


def pending_labels(
    db_path: str, *, only_passed: bool = False, only_picks: bool = False
) -> pl.DataFrame:
    """(run_id, ticker, run_date, horizon) rows that have no outcome yet;
    `only_passed` limits it to screen survivors (the per-run upkeep),
    `only_picks` to the top picks (the daily email's scorecard)."""
    if only_picks:
        sql = "SELECT p.run_id, p.ticker, r.run_at FROM picks p JOIN runs r ON r.id = p.run_id"
    else:
        where = " WHERE c.passed_filter = 1" if only_passed else ""
        sql = "SELECT c.run_id, c.ticker, r.run_at FROM candidates c JOIN runs r ON r.id = c.run_id"
        sql += where
    with get_session(db_path) as session:
        rows = exec_sql(session, text(sql)).all()
        done = set(
            exec_sql(
                session, text("SELECT run_id, ticker, horizon_days FROM candidate_outcomes")
            ).all()
        )
    out = [
        (run_id, ticker, datetime.fromisoformat(str(run_at)).date(), h)
        for run_id, ticker, run_at in rows
        for h in HORIZONS
        if (run_id, ticker, h) not in done
    ]
    return pl.DataFrame(out, schema=_PENDING_SCHEMA, orient="row")


# Days past a window's close after which a ticker with no stored prices
# around its run date is dropped instead of asked for again: Yahoo never had
# it (the first discover runs saved words like TABLE and READ as tickers),
# and every model review spent a download on each of them.
GIVE_UP_DAYS = 45


def _drop_never_priced(pending: pl.DataFrame, today: date) -> pl.DataFrame:
    """`pending` minus the rows long past their window whose ticker the bar
    store has no prices for on the run date (it asked from before then)."""
    if bar_store.store_dir() is None or pending.is_empty():
        return pending
    age = (pl.lit(today) - pl.col("run_date")).dt.total_days()
    old = pending.filter(age >= (pl.col("horizon") + 1) * 7 / 5 + 3 + GIVE_UP_DAYS)
    # ticker -> (asked-from, first bar), or None when nothing is stored
    span: dict[str, tuple[date, date] | None] = {}
    for ticker in old["ticker"].unique().to_list():
        stored = bar_store.load(ticker)
        span[ticker] = (
            None
            if stored is None or stored.frame.is_empty()
            else (stored.requested_from, stored.frame[DATE][0])
        )

    def never_priced(ticker: str, run_date: date, horizon: int) -> bool:
        if ticker not in span or (today - run_date).days < (horizon + 1) * 7 / 5 + 3 + GIVE_UP_DAYS:
            return False  # still inside its grace period
        s = span[ticker]
        return s is None or s[0] <= run_date < s[1]

    keep = [
        not never_priced(*row)
        for row in pending.select("ticker", "run_date", "horizon").iter_rows()
    ]
    kept = pending.filter(pl.Series(keep, dtype=pl.Boolean))
    if kept.height < pending.height:
        gone = sorted({t for t, k in zip(pending["ticker"], keep, strict=True) if not k})
        logger.info(
            "Labels: %d outcome(s) skipped — no prices on the run date for %d ticker(s) (%s%s)",
            pending.height - kept.height,
            len(gone),
            ", ".join(gone[:8]),
            ", ..." if len(gone) > 8 else "",
        )
    return kept


def label_candidates(
    db_path: str,
    *,
    fetch_panel: Callable[[list[str]], PricePanel] | None = None,
    only_passed: bool = False,
    only_picks: bool = False,
) -> int:
    """Write every outcome whose window has closed; returns rows written."""
    pending = pending_labels(db_path, only_passed=only_passed, only_picks=only_picks)
    # A window needs 1 + horizon trading days; ~7/5 calendar days each plus
    # a holiday margin. Skip rows that cannot have closed so a routine run
    # doesn't download prices for hundreds of names it can't label yet.
    if not pending.is_empty():
        age = (pl.lit(date.today()) - pl.col("run_date")).dt.total_days()
        pending = pending.filter(age >= (pl.col("horizon") + 1) * 7 / 5 + 3)
    if fetch_panel is None:  # the store is evidence only for its own downloads
        pending = _drop_never_priced(pending, date.today())
    if pending.is_empty():
        return 0
    tickers = sorted(pending["ticker"].unique().to_list())
    panel = (fetch_panel or (lambda t: download_panel(t, years=2)))(tickers)
    spy_frame = panel.spy.filter(pl.col("SPY").is_not_null() & pl.col("SPY").is_not_nan())
    cal = spy_frame[DATE].to_numpy().astype("datetime64[D]")
    close = spy_frame.select(DATE).join(panel.close, on=DATE, how="left")
    spy = spy_frame["SPY"].to_numpy()

    rows: list[CandidateOutcome] = []
    suspect: set[str] = set()
    for rec in pending.iter_rows(named=True):
        if rec["ticker"] not in close.columns:
            continue
        # First bar strictly after the run date, then `horizon` bars on.
        entry_pos = int(np.searchsorted(cal, np.datetime64(rec["run_date"]), side="right"))
        exit_pos = entry_pos + int(rec["horizon"])
        if exit_pos >= len(cal):
            continue  # window still open
        px = close[rec["ticker"]]
        px_in, px_out = px[entry_pos], px[exit_pos]
        spy_in, spy_out = spy[entry_pos], spy[exit_pos]
        values = (px_in, px_out, spy_in, spy_out)
        if any(v is None or np.isnan(v) or v <= 0 for v in values):
            continue
        # A price that multiplies overnight is a data fault, not a return:
        # left unlabelled (and asked again next time) rather than stored.
        if suspect_rise(px.slice(entry_pos, exit_pos - entry_pos + 1).to_list()) is not None:
            suspect.add(rec["ticker"])
            continue
        ret = (px_out / px_in - 1) * 100
        spy_ret = (spy_out / spy_in - 1) * 100
        rows.append(
            CandidateOutcome(
                run_id=int(rec["run_id"]),
                ticker=rec["ticker"],
                horizon_days=int(rec["horizon"]),
                entry_date=str(cal[entry_pos]),
                exit_date=str(cal[exit_pos]),
                return_pct=float(ret),
                spy_return_pct=float(spy_ret),
                excess_pct=float(ret - spy_ret),
            )
        )
    with get_session(db_path) as session:
        for row in rows:
            session.add(row)
    if suspect:
        # Info, not warning: the same names are skipped again every month,
        # and a skipped label needs nothing done about it.
        logger.info(
            "Labels: skipped %s — the price rose %.0f-fold or more in one session inside the "
            "window (a split Yahoo never recorded, or a reused ticker)",
            ", ".join(sorted(suspect)),
            SUSPECT_DAY_RISE,
        )
    logger.info("Labeled %d candidate outcomes (%d pending)", len(rows), pending.height)
    return len(rows)


def grade_shadow_scores(db_path: str, horizon: int = 21) -> dict[str, float | int | None]:
    """Live, truly out-of-sample check of the model: the percentile each
    run recorded for its survivors (score_breakdown["model"]) against the
    excess return those names then realized. Spearman IC per entry date,
    averaged.

    Grading is per entry date, not per run: same-day re-runs share one
    price window, so counting each would repeat one observation (Sep 2026:
    9 "runs" were 2 dates). A name on several of a day's runs keeps its
    latest run's row. `windows` counts dates whose windows don't overlap —
    the number of independent observations behind the mean."""
    with get_session(db_path) as session:
        rows = exec_sql(
            session,
            text(
                "SELECT c.run_id, c.ticker, c.score_breakdown, o.entry_date, o.exit_date, "
                "o.excess_pct FROM candidates c "
                "JOIN candidate_outcomes o ON o.run_id = c.run_id AND o.ticker = c.ticker "
                "WHERE o.horizon_days = :h AND c.score_breakdown LIKE '%\"model\"%'"
            ),
            params={"h": horizon},
        ).all()
    frame = (
        pl.DataFrame(
            [
                (
                    run_id,
                    ticker,
                    (json.loads(bd).get("model") or {}).get("percentile"),
                    str(entry),
                    str(exit_),
                    excess,
                )
                for run_id, ticker, bd, entry, exit_, excess in rows
            ],
            schema={
                "run_id": pl.Int64,
                "ticker": pl.String,
                "pct": pl.Float64,
                "entry": pl.String,
                "exit": pl.String,
                "excess": pl.Float64,
            },
            orient="row",
        )
        .drop_nulls()
        .sort("run_id")
    )
    runs = frame["run_id"].n_unique()
    frame = frame.unique(subset=["entry", "ticker"], keep="last", maintain_order=True)
    ics: list[float] = []
    windows, window_end = 0, ""
    for (entry,), g in frame.sort("entry").group_by("entry", maintain_order=True):
        if g.height < 5:
            continue
        ic = g.select(pl.corr(pl.col("pct").rank(), pl.col("excess").rank())).item()
        if ic is None or np.isnan(ic):
            continue
        ics.append(ic)
        if entry >= window_end:
            windows, window_end = windows + 1, g["exit"].max()
    return {
        "runs": runs,
        "dates": len(ics),
        "windows": windows,
        "names": frame.height,
        "mean_ic": float(np.mean(ics)) if ics else None,
        "hit_rate": float(np.mean([ic > 0 for ic in ics])) if ics else None,
    }
