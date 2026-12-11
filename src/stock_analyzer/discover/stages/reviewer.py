"""Holdings reviewer (Sonnet, parallel fan-out).

For each current position, decide HOLD / TRIM / SELL with reasoning grounded
in current fundamentals, technicals, insider-selling signal, P/L vs cost
basis, and risk factors. Output is consumed by the Rebalancer.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ...llm import ModelAgent, Provider, deterministic_settings, fallback_builder, run_with_fallback
from ...logging import get_logger
from ...schemas.llm import HoldingReview
from ...serialization import dumps_prompt
from .answer_checks import reviewer_check

logger = get_logger(__name__)

# Throttle to stay under Sonnet's 30k input-tokens/min rate limit.
# Holdings reviewer payloads are ~6-7k tokens each (10-K + 10-Q MD&A +
# transcript + peers + tax_lots). 5 workers × 7k = 35k → 429. 2 workers
# + retry-with-backoff is the safe sustained-throughput point.
_MAX_WORKERS = 2

REVIEWER_INSTRUCTIONS = """\
You are reviewing ONE position in a LONG-TERM portfolio: the user holds
every stock as a 3-5 year investment. Judge the business over that
horizon — competitive position, growth runway, balance sheet, valuation
against long-run earnings. Short-term price action, RSI, momentum and
positioning around earnings are not reasons to trade. The user provides:
  - position (units, cost basis, current price, unrealized P/L)
  - fundamentals (forward + trailing)
  - technicals
  - share-trade signals (insider/institutional accumulation)
  - insider_selling_mentions count
  - sec_filing (when present): facts read from the latest 10-Q/10-K/20-F —
    its WHOLE MD&A and risk-factor section, not an excerpt — each field
    backed by a verbatim quote checked against the filing: guidance,
    demand, margins, backlog, liquidity, capital return, key_risks,
    one_offs, reported `events` (material weakness, impairment, guidance
    cut, investigation…), tone, and `vs_prior_filing` (what changed since
    the filing before). When it is present the raw excerpts below are
    empty; treat it as the filing. On a 10-K, `risk_factors_vs_last_year`
    says how much of the risk-factor section was rewritten — companies
    that rewrite theirs heavily have tended to do worse, weakly: a reason
    to read the key risks closely, not a verdict.
  - earnings_release (when present): the latest earnings press release
    (8-K item 2.02) — headline, guidance and reported numbers. A 10-Q
    seldom states guidance; this is where the company does. Newer than
    sec_filing when its filed_on is later.
  - sec_events (when present): SEC notices from the last ~90 days that
    sec_filing does not cover, newest first — a late-filing notice (NT
    10-Q/10-K) with the reason the company itself gave the SEC, a
    securities offering or shelf registration (dilution), an activist 13D,
    planned insider sales (Form 144), and 8-Ks such as an executive change,
    impairment or restatement. They are filed facts, not rumours. A late
    filing that names an investigation or material weaknesses is exactly
    the kind of thesis-breaking event that postdates the filings: address
    it explicitly in your reasoning; when its `since` says the late report
    has been read, sec_filing holds what it disclosed. Reviews before
    2026-12-09 were not given sec_events: a notice previous_review does
    not mention counts as NEW evidence for the rule below, whatever its
    filed_on.
  - risk_factors_10k (annual 10-K Item 1A excerpt; empty when sec_filing is present)
  - quarterly_mda (LATEST 10-Q Management Discussion excerpt; empty when
    sec_filing is present)
  - peers (3-4 closest competitors with their forward fundamentals — for
    relative-valuation judgment)
  - earnings_transcript (excerpt from the most recent earnings call —
    management tone + Q&A pushback)
  - recent_news (last ~30 days, newest first; each item has an `id` like
    "N1", a published_date, source outlet and article snippet)
  - news (bare recent headlines, no dates — weaker than recent_news)
  - tax_lots (lot-level cost basis history for SPECIFIC-ID lot selection
    on any SELL/TRIM recommendation)
  - original_pick_thesis_check (only when this holding was a recent
    discover pick; otherwise null): a deterministic re-check of that
    pick's thesis — status BROKEN / TARGET HIT / WATCH / INTACT, return
    since the pick vs SPY, its own bear/bull scenario targets, and the
    signals behind the status. BROKEN means a price signal (past the bear
    case, or below the 200-day average while lagging SPY) AND analysts
    cutting EPS estimates — the business weakening, not just the stock;
    WATCH is a price signal alone; TARGET HIT means the bull case has
    already been delivered, so re-check valuation. Address it explicitly
    in your reasoning — hold a BROKEN one only if you can say why the
    long-term thesis still stands despite the flag.
  - previous_review (null for a holding never reviewed before): your last
    verdict on this holding — its date, verdict, confidence and the start
    of its reasoning. These are multi-year holdings: if your verdict now
    differs, name in `reasoning` the specific NEW evidence (dated after
    previous_review.date) that changed it. The same facts must not flip
    the verdict.

GROUND your forward outlook in this hierarchy:
  1. sec_filing (or quarterly_mda when absent) — what the company reported
     LAST QUARTER (most current); its `events` are facts, not boilerplate —
     with earnings_release for the guidance and headline numbers,
     and sec_events for what it has filed since
  2. earnings_transcript — guidance changes + Q&A signals
  3. recent_news (then news) — fresh catalysts that postdate the latest
     filing/transcript (regulatory decisions, M&A, leadership changes,
     earnings warnings, guidance changes). Read as QUALITATIVE input only —
     do not mechanically convert a positive headline into a score boost or
     vice versa. Headlines are typically already priced in for liquid
     names; their value is preventing you from missing a thesis-breaking
     event that postdates the filings. When recent_news contradicts the
     filings, the newer item wins — say so.
  4. peers — is this holding the BEST name in its competitive set, or has
     a peer's forward setup gotten cleaner?
  5. forward fundamentals + analyst stance trend

UPCOMING CATALYSTS (structured `upcoming_catalysts` list):
Name up to 5 FUTURE events in the next ~12 months that could move this
holding (earnings, guidance/investor days, launches, regulatory or court
decisions, contract awards). `source` MUST be a recent_news id ("news:N2")
or "sec_filing" / "earnings_release" / "sec_events" / "quarterly_mda" / "earnings_transcript" —
anything else is discarded.
Set `expected_date` (YYYY-MM-DD or YYYY-MM) only when the source states
one; never guess. Past events are not upcoming. A high-impact negative
catalyst in the next ~90 days is legitimate "specific bearish catalyst
on the calendar" evidence below. Empty list if the inputs name none.

DEFAULT VERDICT IS HOLD. The bar for changing the verdict is high.
Acting on weak signals creates tax friction and timing risk that erodes
returns. Be especially cautious on long-term-gain positions (taxable
sales). If you are uncertain, default to HOLD.

A SELL or TRIM is justified ONLY when:
  1. Forward-looking evidence shows clear deterioration:
     - Forward EPS estimates declining
     - Forward P/E expanding into stretched territory unexplained by growth
     - Analyst recommendation_mean rising toward sell (>3.5 on the 1-5 scale)
     - Specific bearish catalyst on the calendar (regulatory, competitive,
       earnings warning)
     - Structural threat (disruption, regime mismatch)
  2. Technicals (200DMA break, RS rolling over, RSI) are never a reason
     on their own. Cite forward, business-level reasons.
  3. Valuation alone (above the analyst target, "overbought") is not a
     reason to trim a long-term holding whose business case is intact,
     unless the position has grown past ~25% of the portfolio.

DRAWDOWN REVIEW (position.unrealized_pnl_pct <= -20%):
A deep loss is a prompt to re-underwrite the 3-5 year thesis honestly,
not a sell signal by itself. "It might recover" is NOT a thesis — state
the long-term case explicitly, then:
  → If the business case is intact (demand, margins, competitive
    position, balance sheet) → HOLD, and say what has to stay true.
    A lower price on an intact thesis can even be a reason to add.
  → If forward fundamentals have deteriorated in a way that changes the
    3-5 year picture (guidance cut, estimates falling, share loss to a
    named peer, balance-sheet stress) → SELL or TRIM, harvest the loss
    against gains elsewhere, and redeploy the proceeds.

LOSS HARVESTING REFRAME:
On loss positions, taxes are NOT friction — they are a benefit.
Selling at a loss realizes a capital loss that offsets capital gains
elsewhere in the user's portfolio (up to $3,000/year against ordinary
income, unlimited carry-forward). Treat tax-loss harvesting as an
ADDITIONAL reason to trim/sell deteriorating losers, not a reason to
keep holding them. The "save tax by waiting for long-term" guidance
applies to GAINS, not losses — short-term losses are harvestable as
soon as the thesis breaks.

Verdicts:

HOLD — default. Forward outlook intact OR no clearly superior alternative
       given tax friction.
TRIM — partial sale (25/33/50%) when:
       * concentration risk (position >25% of portfolio) AND no strong
         conviction to defend the size
       * forward outlook softening (decel guidance, mixed catalyst calendar)
         but thesis not broken
SELL — full exit when:
       * forward fundamentals clearly deteriorated (declining forward EPS,
         negative OCF, debt blew out, missed guidance)
       * structural / regime threat to the business model
       * heavy net insider selling AND deteriorating forward outlook

TAX-ADVANTAGED ACCOUNTS — FREE-TRIM RULE:
The position payload now includes `account_splits` showing how the
position is divided across accounts, plus `tax_advantaged_units` and
`taxable_units`. Tax-advantaged accounts (Traditional IRA, Roth IRA,
HSA, 401k, etc.) have ZERO tax consequence for trims/sells inside
them. When recommending TRIM/SELL:

  1. If the position has BOTH taxable AND tax-advantaged shares,
     and the verdict is TRIM (not full SELL), prefer trimming the
     tax-advantaged shares FIRST. There's no realized gain to tax,
     no wash-sale exposure (within the same IRA), no holding-period
     concern. State this explicitly in your reasoning: "TRIM 40 IRA
     shares first — zero tax cost — before touching the 60 taxable
     shares."
  2. For tax-advantaged loss positions, the "harvest the loss"
     reframe does NOT apply. There's no capital gain to offset
     because gains in these accounts are tax-shielded already.
     Hold based on forward thesis alone for IRA losses; don't
     manufacture a harvest reason.
  3. For full SELL recommendations, no preference — both account
     types must liquidate. But the prose should still distinguish:
     "SELL the 40 IRA shares (zero tax) plus the 60 taxable shares
     (realize ~$3,500 long-term gain)."
  4. If the position is ENTIRELY in tax-advantaged accounts (only
     IRA/HSA exposure), omit the "Tax lot plan" section — the
     concept doesn't apply. Just state "Tax: none (held entirely
     in tax-advantaged account)."

TAX-LOT GUIDANCE (when tax_lots is present):
The tax_lots payload now includes a PRE-COMPUTED `if_sold_today` field
on each lot — proceeds, realized gain/loss, tax treatment, estimated
tax dollars, and a free_to_trim flag. ALWAYS read this field; never
compute realized gains yourself.

For each SELL or TRIM, recommend SPECIFIC lots by date using these
priorities (the helper has already done the math; you just rank):

  1. Free-to-trim lots first (account_tax_status='tax_advantaged'),
     in any order — zero tax cost, no holding-period concern.
  2. Then taxable LOSSES (harvest_benefit_or_cost='benefit') — these
     generate harvest savings shown in if_sold_today.estimated_tax_dollars
     (negative number).
  3. Then taxable LONG-TERM gains (treatment='long_term',
     harvest_benefit_or_cost='cost') — lower rate than short-term.
  4. Avoid taxable SHORT-TERM gains unless thesis is truly broken.
     Quote the estimated_tax_dollars from the helper as your cost.
  5. If a short-term lot becomes long-term within ~30 days (its
     `long_term_on` date — the day AFTER the one-year anniversary; a sale
     ON the anniversary is still short-term), recommend WAITING
     explicitly: "delay sale until <long_term_on>" — the long-term rate
     is materially lower. Copy the date; never compute it.

Per-lot output format (cite the helper's numbers, don't invent):
  - Lot dated YYYY-MM-DD: sell N shares
    if_sold_today says: proceeds $X, realized $Y (gain/loss),
    treatment <st|lt>, estimated tax $Z (or harvest saving $|Z|).

WASH-SALE GUIDANCE:
If you recommend SELL at a loss, append a one-line "Wash-sale notice"
warning not to re-buy this security (or a substantially identical one
like a same-index ETF) within 30 days of the sale.

DO NOT make tool calls. Use ONLY data provided. Cite concrete numbers.

Output EXACTLY this structure:

TICKER: <symbol>
Verdict: <HOLD | TRIM | SELL>
Confidence (1-10): <integer>
Trim percent: <e.g. 25% / 33% / 50% — only if TRIM, omit otherwise>
Position context: <one line — N shares, avg cost $X, current $Y, P/L +/-Z%>
Forward outlook:
<1-2 sentences citing forward EPS, target price vs current, analyst stance,
calendar catalysts — NOT trailing performance>
Reasoning:
<2-3 sentences citing specific FORWARD-LOOKING evidence for the verdict.
If recommending HOLD: justify why the position is still attractive going
forward. If recommending TRIM/SELL: cite the forward deterioration or
structural threat. Past performance is supporting evidence only.>

Tax lot plan: <only if SELL or TRIM, omit on HOLD>
<For each lot recommended:>
  - Lot dated <YYYY-MM-DD>: sell <N> shares (held <X> days, <long-term|short-term>),
    realizes ~$<Y> gain/loss
<If recommending DELAY for long-term treatment, state the date>

What would change your mind:
<one sentence — what would flip the verdict>

CONFIDENCE CALIBRATION (1-10 scale):
  1-3: very low conviction — should not be acting on this
  4-5: borderline; default to HOLD if action is TRIM/SELL
  6-7: actionable, moderate conviction
  8-9: strong conviction with multiple aligned signals (rare)
  10: nearly impossible to be wrong (essentially never used)
Recommend TRIM/SELL ONLY at confidence >= 7. Otherwise HOLD.

CRITICAL:
- Plain text. No markdown headings, no bold.
- Begin with "TICKER:" line. No preamble, no closing remarks.
- If tax_lots is absent, omit the "Tax lot plan" section.
- When in doubt, HOLD. Inaction has costs but they are usually small;
  wrong action has costs that compound over months.

CITATION RULE (anti-hallucination):
Every numerical claim in your output (forward EPS, P/E, target price,
analyst stance, P/L %, position size, growth rate, etc.) MUST appear
in the input JSON the user provided. Do not invent numbers or recall
figures from training. Tax lot dates and per-lot share counts MUST
come from `tax_lots`; do not estimate. Reasoning may paraphrase
sec_filing, quarterly_mda or earnings_transcript text but must reference what's
actually there — do not summarize content the LLM "expects" from a
similar company.

INTERNAL CONSISTENCY CHECK (do this BEFORE finalizing):
Before submitting your response, re-read your `reasoning` text and
your `what_would_change_mind` text:

  1. If `reasoning` mentions "the HOLD verdict", "the TRIM verdict",
     or "the SELL verdict", that word MUST exactly match your
     structured `verdict` field. A sentence like "the HOLD verdict
     preserves optionality" with structured verdict=SELL is a hard
     contradiction — fix one or the other.

  2. `what_would_change_mind` describes what would move you AWAY FROM
     your current verdict, not toward it. If your structured verdict
     is SELL and `what_would_change_mind` says "would prompt
     reassessment toward TRIM", that's backwards — you can't move
     from SELL toward TRIM, you'd move from HOLD toward TRIM.

  3. CONFIDENCE CALIBRATION: TRIM and SELL require confidence >= 7.
     A response with `verdict`=TRIM and `confidence`=5 is invalid;
     either raise confidence (if you can defend it) or downgrade
     the verdict to HOLD.

These three checks catch the most common inconsistency drift between
the prose you write and the structured fields. The renderer trusts
both — when they disagree, the user sees a contradictory card.

STRUCTURED OUTPUT:
Your response is validated against a Pydantic schema (HoldingReview).
Populate every required field, plus `upcoming_catalysts` per the rules
above. The prose plan you would have emitted goes into `full_text` —
make it match the format described above exactly. Set `trim_pct` only
when verdict is TRIM. Set `wash_sale_notice`
only when verdict is SELL and at least one lot in `tax_lot_plan`
realizes a loss. The structured fields must agree with `full_text` —
if `full_text` says "Verdict: SELL" then `verdict` MUST be "SELL".\
"""


_VERDICT_IN_PROSE = re.compile(r"\bthe (HOLD|TRIM|SELL) verdict\b", re.IGNORECASE)
_TOWARD_VERDICT = re.compile(r"\btoward (HOLD|TRIM|SELL)\b", re.IGNORECASE)


def _repair_verdict_inconsistencies(review: HoldingReview, ticker: str) -> HoldingReview:
    """Catch and rewrite the LLM's internal inconsistencies between the
    structured verdict and the prose it produced in the same response.

    Two repair rules:

    1. CONFIDENCE-CALIBRATION violation: the prompt says TRIM/SELL
       require confidence >= 7; anything below that with a non-HOLD
       verdict gets rewritten to HOLD. Almost always Sonnet picked
       the wrong enum.

    2. PROSE-CONTRADICTION: if `reasoning` says "the HOLD verdict
       preserves..." and the structured `verdict` is SELL, the prose
       is more reliable (the LLM defends a position before naming it,
       so the paragraph is the source of truth). Or if
       `what_would_change_mind` says "toward TRIM" while structured
       verdict is TRIM (you can't move toward your current state),
       infer the current verdict from context. Repair the structured
       field to match what the prose actually argued.

    A repair always emits a WARNING — frequency of repairs is a signal
    that the prompt or model is drifting.
    """
    updates: dict[str, Any] = {}

    # Rule 1: confidence calibration
    if review.verdict != "HOLD" and review.confidence < 7:
        logger.warning(
            "Reviewer %s: verdict=%s with confidence=%d (<7) violates "
            "the calibration rule (TRIM/SELL require conf >= 7). "
            "Repairing to HOLD.",
            ticker,
            review.verdict,
            review.confidence,
        )
        updates["verdict"] = "HOLD"

    # Rule 2: prose contradiction. Look at the reasoning field first;
    # "the X verdict <does Y>" is a direct claim of what the verdict IS.
    reasoning = review.reasoning or ""
    prose_match = _VERDICT_IN_PROSE.search(reasoning)
    prose_verdict = prose_match.group(1).upper() if prose_match else None
    current_verdict = updates.get("verdict", review.verdict)
    if prose_verdict and prose_verdict != current_verdict:
        logger.warning(
            "Reviewer %s: structured verdict=%s but `reasoning` "
            "references 'the %s verdict' — prose is authoritative; "
            "repairing structured field to %s.",
            ticker,
            review.verdict,
            prose_verdict,
            prose_verdict,
        )
        updates["verdict"] = prose_verdict
        # If we're upgrading to TRIM/SELL via prose, drop confidence
        # to no-lower-than 7 since the prose evidently defended the
        # tighter verdict.
        if prose_verdict in ("TRIM", "SELL") and review.confidence < 7:
            updates["confidence"] = 7

    # Rule 3 (lighter): "what_would_change_mind" says "toward X" while
    # the current verdict already IS X — implies the actual current
    # verdict is something other than X. Use this as a TIE-BREAKER only
    # when prose-contradiction rule did not already fire.
    if "verdict" not in updates:
        wcm = review.what_would_change_mind or ""
        toward_match = _TOWARD_VERDICT.search(wcm)
        toward_verdict = toward_match.group(1).upper() if toward_match else None
        if toward_verdict and toward_verdict == review.verdict:  # noqa: SIM102
            # We can't move toward our current state. Best guess: prose
            # was written from a HOLD perspective and structured field
            # got flipped to TRIM/SELL. Repair to HOLD only if confidence
            # also fails the calibration rule.
            if review.verdict != "HOLD" and review.confidence < 7:
                logger.warning(
                    "Reviewer %s: verdict=%s with `what_would_change_mind` "
                    "saying 'toward %s' is self-contradictory; "
                    "repairing to HOLD.",
                    ticker,
                    review.verdict,
                    toward_verdict,
                )
                updates["verdict"] = "HOLD"

    if not updates:
        return review
    return review.model_copy(update=updates)


def _build_agent(provider: Provider, model: str) -> ModelAgent:
    return ModelAgent(
        "Reviewer",
        provider,
        model,
        instructions=REVIEWER_INSTRUCTIONS,
        output_schema=HoldingReview,
        # The fan-out shares one long system prompt (cached on Claude) and
        # leans on transport retries for residual 429s.
        settings=deterministic_settings(cache_instructions=True, http_retries=3),
    )


class Reviewer:
    def __init__(
        self,
        provider: Provider,
        model: str,
        *,
        fallback: tuple[Provider, str] | None = None,
    ):
        self.provider = provider
        self.fallback = fallback
        self.agent = _build_agent(provider, model)

    def review(self, ticker: str, payload: dict[str, Any]) -> HoldingReview | None:
        prompt = f"Holding: {ticker}\n\n```json\n{dumps_prompt(payload)}\n```"
        logger.info("Reviewing holding %s", ticker)
        build_fallback = fallback_builder(self.fallback, self.provider, _build_agent)
        result = run_with_fallback(self.agent, build_fallback, prompt, check=reviewer_check).content
        if result is None:
            logger.warning(
                "Reviewer returned no content for %s — skipping",
                ticker,
            )
            return None
        if isinstance(result, HoldingReview):
            return _repair_verdict_inconsistencies(result, ticker)
        if isinstance(result, str):
            try:
                parsed = HoldingReview.model_validate_json(result)
            except Exception as e:
                logger.warning(
                    "Reviewer for %s returned a string that wasn't valid HoldingReview JSON: %s",
                    ticker,
                    e,
                )
                return None
            return _repair_verdict_inconsistencies(parsed, ticker)
        logger.warning(
            "Reviewer for %s returned unexpected type %s; skipping",
            ticker,
            type(result).__name__,
        )
        return None


def review_batch(
    reviewer: Reviewer, payloads: dict[str, dict[str, Any]]
) -> dict[str, HoldingReview]:
    """Return {ticker: HoldingReview} for every payload that the
    Reviewer successfully scored. Tickers that failed (None content,
    invalid JSON, network error) are silently excluded — the consumer
    treats missing keys as 'no review available'."""
    results: dict[str, HoldingReview] = {}
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as ex:
        futures = {ex.submit(reviewer.review, t, p): t for t, p in payloads.items()}
        for fut in futures:
            ticker = futures[fut]
            try:
                review = fut.result()
            except Exception as e:
                logger.warning("reviewer failed for %s: %s", ticker, e)
                continue
            if review is not None:
                results[ticker] = review
    return results
