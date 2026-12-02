"""`model-review` — the monthly check-up for the forward-return model and
the screen score, emailed. No LLM calls; yfinance prices only.

  1. Backfill any pick forecast fields still NULL, and label every
     candidate outcome whose window has closed.
  2. Retrain the shadow model (21-day, beta-neutral, 15 years). If it ever
     passes the walk-forward gate, the screen starts using it — the email
     says so in its subject.
  3. Grade the percentiles earlier runs recorded in shadow against what
     those names then did: the only test on data the model never saw.
  4. `validate-screen`: IC of every screen sub-score (fundamentals included,
     as run history accumulates) and the Ranker's forecast calibration.
  5. History upkeep (db/retention.py), so history stays trimmed even in a
     month with no discover/rebalance run.

Cron (scripts/run_model_review.sh) runs it on the 1st of each month.
"""

from __future__ import annotations

import io
import traceback
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date
from typing import Any

from dotenv import load_dotenv

from ..config import Settings
from ..data.universe_base import sp500
from ..logging import get_logger

logger = get_logger(__name__)


@dataclass
class Section:
    title: str
    text: str
    failed: bool


def _section(title: str, fn) -> Section:
    buf = io.StringIO()
    failed = False
    try:
        with redirect_stdout(buf):
            fn()
    except Exception:
        failed = True
        buf.write(f"FAILED:\n{traceback.format_exc()}")
    return Section(title, buf.getvalue().rstrip(), failed)


def plain_text(sections: list[Section]) -> str:
    return "\n".join(f"== {s.title} ==\n{s.text}\n" for s in sections)


def render_html(subject: str, sections: list[Section], facts: dict[str, Any], *, day: date) -> str:
    """The review as an HTML email: verdict chips, a short summary, then each
    section's report in a monospace block so its columns stay aligned."""
    from ..email_kit import AMBER, GREEN, GREY, LINE, MUTED, RED, card, esc, note, page, pill

    accepted = facts.get("accepted")
    chips = [
        pill("Model accepted", *GREEN)
        if accepted
        else pill("Still in shadow", *AMBER)
        if accepted is False
        else pill("Retrain failed", *RED)
    ]
    failed = [s for s in sections if s.failed]
    chips.append(
        pill(f"{len(failed)} section(s) failed", *RED)
        if failed
        else pill("All sections ran", *GREY)
    )

    glance: list[str] = []
    if facts.get("model_ic") is not None:
        glance.append(
            f"Retrained model: out-of-sample IC <b>{facts['model_ic']:+.4f}</b> "
            f"(t {facts.get('model_t', 0):+.2f}) against the screen's "
            f"<b>{facts.get('baseline_ic', 0):+.4f}</b> — "
            + (
                "good enough, the screen now uses it."
                if accepted
                else "not good enough to replace the screen."
            )
        )
    if facts.get("shadow_ic") is not None:
        glance.append(
            f"Shadow scores on live runs: mean IC <b>{facts['shadow_ic']:+.3f}</b> over "
            f"{facts['shadow_windows']} independent 21-day window(s)"
            + (" — too few to judge yet (needs 6+)." if facts["shadow_windows"] < 6 else ".")
        )
    elif facts.get("shadow_none"):
        glance.append("Shadow scores on live runs: no closed 21-day window yet.")
    if facts.get("labeled") is not None:
        glance.append(f"New candidate outcomes labeled: <b>{facts['labeled']}</b>.")
    for s in failed:
        glance.append(
            f"<span style='color:{RED[0]}'><b>{esc(s.title)}</b> failed — traceback below.</span>"
        )

    pre = (
        f"<pre style='font-family:SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;"
        f"line-height:1.45;white-space:pre;overflow-x:auto;margin:8px 0 0 0;padding:10px;"
        f"background:#f9fafb;border:1px solid {LINE};border-radius:6px'>"
    )
    body = []
    if glance:
        body.append(
            "<ul style='margin:14px 0 4px 0;padding-left:20px'>"
            + "".join(f"<li style='margin:4px 0'>{g}</li>" for g in glance)
            + "</ul>"
        )
    for s in sections:
        body.append(
            card(
                f"<div style='font-weight:700;font-size:14px'>{esc(s.title)}"
                + (" " + pill("failed", *RED) if s.failed else "")
                + "</div>"
                + (
                    f"{pre}{esc(s.text)}</pre>"
                    if s.text
                    else f"<div style='color:{MUTED}'>No output.</div>"
                ),
                accent=RED[0] if s.failed else None,
            )
        )
    body.append(
        note(
            "Monthly check-up of the forward-return model and the screen score. "
            "No LLM calls; Yahoo prices only. IC = rank correlation between a score and "
            "what the names then did; above 0 means the score helped."
        )
    )
    return page(subject, "".join(body), kicker="Model review", chips=chips, day=day,
                boxed=False, max_width=860)  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="model-review", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--print", dest="print_only", action="store_true", help="print instead of emailing"
    )
    args = parser.parse_args(argv)
    load_dotenv()
    settings = Settings()
    db = settings.discover_db_path
    facts: dict[str, Any] = {"accepted": None}

    def labels() -> None:
        from ..db.backfill import backfill_pick_forecasts
        from ..ml.labels import label_candidates

        filled = {k: v for k, v in backfill_pick_forecasts(db).items() if v}
        if filled:
            print(f"Pick forecast fields backfilled from stored run text: {filled}")
        facts["labeled"] = label_candidates(db)
        print(f"New candidate outcomes labeled: {facts['labeled']}")

    def train() -> None:
        from ..ml.dataset import build_dataset, load_panel
        from ..ml.ranker_model import format_model_report, save_model, walk_forward

        panel = load_panel(list(sp500()), settings.model_cache_dir, years=15)
        result = walk_forward(
            build_dataset(panel), panel.calendar(), horizon=21, label_kind="beta_adj"
        )
        facts["accepted"] = result.accepted
        m = result.metrics
        facts["model_ic"] = m["model"].get("ic_mean")
        facts["model_t"] = m["model"].get("t_stat")
        facts["baseline_ic"] = m["baseline_trend_score"].get("ic_mean")
        print(format_model_report(result))
        print(f"Saved as model version {save_model(db, result)}")

    def shadow() -> None:
        from ..ml.labels import grade_shadow_scores

        g = grade_shadow_scores(db, horizon=21)
        if not g["dates"]:
            facts["shadow_none"] = True
            print("No run has both shadow percentiles and a closed 21-day window yet.")
            return
        facts["shadow_ic"], facts["shadow_windows"] = g["mean_ic"], g["windows"]
        print(
            f"{g['dates']} run dates ({g['runs']} runs), {g['names']} names: mean per-date IC "
            f"{g['mean_ic']:+.3f}, positive on {g['hit_rate']:.0%} of dates.\n"
            f"Independent 21-day windows so far: {g['windows']} — overlapping windows "
            f"share most of their days, so this, not the run count, is the evidence "
            f"(needs 6+ before it means much)"
        )

    def screen() -> None:
        from .validate_screen import main as validate_main

        validate_main(["--horizon", "63"])

    def upkeep() -> None:
        from ..db.retention import RetentionPolicy, default_file_targets, run_history_upkeep

        report = run_history_upkeep(
            db,
            policy=RetentionPolicy(
                text_days=settings.history_text_retention_days,
                session_days=settings.history_session_retention_days,
                candidate_days=settings.history_candidate_retention_days,
                keep_models=settings.history_keep_model_versions,
                file_days=settings.history_file_retention_days,
                reference_days=settings.history_reference_retention_days,
                vacuum_min_free_pct=settings.history_vacuum_min_free_pct,
                warn_mb=settings.history_db_warn_mb,
            ),
            file_targets=default_file_targets(settings.model_cache_dir),
            label_outcomes=False,  # section 1 labels every candidate, not just survivors
        )
        print(report.summary())

    sections = [
        _section("1. Candidate outcomes", labels),
        _section("2. Shadow model retrain (21d, beta-neutral, 15y)", train),
        _section("3. Shadow model on live runs", shadow),
        _section("4. Screen score and forecast calibration (validate-screen)", screen),
        _section("5. History upkeep (trim old prose, logs, files)", upkeep),
    ]
    status = {True: "MODEL ACCEPTED — screen now uses it", False: "model still in shadow"}.get(
        facts["accepted"], "retrain failed"
    )
    subject = f"Model review {date.today():%b-%d}: {status}"
    if args.print_only or not settings.email_to:
        print(subject + "\n\n" + plain_text(sections))
        return
    from ..reporting.smtp import SmtpServer

    SmtpServer().send_email(
        settings.email_to,
        subject,
        render_html(subject, sections, facts, day=date.today()),
        content_type="html",
    )
    logger.info("Model review emailed to %s", settings.email_to)


if __name__ == "__main__":
    main()
