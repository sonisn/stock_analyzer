"""Comparative ranker — one high-effort reasoning call per consensus round.

Takes all candidate analyses + user holdings, picks top N with comparative
theses. This is the highest-leverage stage in the pipeline — reasoning
depth pays off here vs N isolated per-ticker calls. By default it runs
one round per provider in `DISCOVER_RANKER_PROVIDERS` (claude, gemini,
openai) and majority-votes ticker membership across the rounds, so
disagreement reflects genuinely different models rather than one model's
own sampling stochasticity. A single-round config (one provider) still
works — `rank()` short-circuits to a plain single call.
"""

from __future__ import annotations

from typing import Any

from ...llm import (
    Check,
    ModelAgent,
    Provider,
    RunResult,
    fallback_builder,
    reasoning_settings,
    run_with_fallback,
)
from ...logging import get_logger
from ...schemas.llm import AnalystReport, CorrelatedPair, RankerOutput, RankerPick
from ...usage import BUDGET, estimate_cost
from ..catalysts import format_catalyst_block
from .answer_checks import ranker_check

logger = get_logger(__name__)

RANKER_INSTRUCTIONS = """\
You are a portfolio manager picking 5 stocks for a LONG-TERM (3-5 year)
hold from a shortlist. The user is a long-term investor: judge each
candidate on the durability of its business, its growth runway and what
it is worth over 3-5 years — not on next quarter's price action. Treat
short-term trend and momentum as timing color, never as the thesis. The user provides one structured analysis per candidate plus a
summary of their current holdings, and optionally a macro regime block.

DO NOT make tool calls. Use ONLY the provided data. Reason comparatively —
the point of this stage is to pick BETWEEN candidates, not validate each
in isolation. If a macro regime block is provided, weight cyclicals vs
defensives appropriately and cite regime fit in your bull thesis where it
materially affects the call (e.g. inverted curve → underweight credit-sensitive
names; high VIX → favor balance-sheet quality).

For each of your 5 picks, output exactly this block:

---
PICK <n>: <TICKER> — <one-sentence thesis>

Why this over alternatives:
<2-3 sentences citing specific other candidates that lost out and why>

Conviction (1-10): <integer>
Time horizon: 3-5 years
Sector concentration check: <does this overlap with the user's current holdings? flag if so>

Bull thesis:
<3-4 sentences synthesizing fundamentals + trend + catalysts>

What you're betting on:
<1-2 sentences making the core assumption explicit>
---

End with a "Pairs not to hold together:" line listing any of your 5 picks
that are highly correlated (same sector + similar drivers).

CRITICAL:
- Plain text only. No markdown headings or bold.
- Pick exactly 5 unless fewer than 5 candidates were provided.
- Order picks by conviction descending.
- The "Why this over alternatives" section is non-optional — name the
  alternatives by ticker.

PROBABILITY-WEIGHTED SCENARIOS:
For each pick, you MUST emit exactly 3 scenarios in the `scenarios` list:
  - bull: optimistic case (thesis fully plays out, multiple expands)
  - base: muted case (thesis half-plays-out, multiple roughly stable)
  - bear: thesis breaks (specific failure mode you can name)

Each scenario has a probability (in [0, 1]) and a target_return_pct,
stated as an ANNUALIZED total return (% per year, price + dividends) over
the 3-5 year horizon — e.g. +18 means ~18%/yr compounded. Annualizing
keeps the numbers comparable across picks and lets them be graded after
one year. The 3 probabilities MUST sum to 1.0.

Probability discipline rules — these catch the common mistakes:
  - DO NOT default to 33/34/33. A pick at conviction 9 should look
    something like 50/35/15 (bull dominant); a conviction 5 should look
    more like 25/40/35 (base dominant); a conviction 7 might be 40/40/20.
  - Bear probability MUST be at least 10% on every pick — even your
    best ideas can fail. A bear<10% means you've miscalibrated.
  - target_return_pct must be conditional on the scenario playing out
    fully. Don't blend — bull is "if the bull scenario hits". Typical
    annualized ranges over 3-5 years: bull +18% to +35%/yr (rarely
    higher), base +5% to +12%/yr, bear -20% to 0%/yr.

CATALYST ANCHORING:
Each candidate carries an "Upcoming catalysts" list (validated: every
item cites real recent news or filings, and none is in the past). Tie
your scenarios to it:
  - Name the specific catalyst each bull and bear scenario hinges on
    in its rationale, when one exists.
  - Weigh a catalyst by what it does to the 3-5 year business, not the
    next few weeks' price: a product cycle, a structural contract or a
    regulatory ruling matters; a single quarter's beat or miss mostly
    doesn't.
  - A high-impact binary event (direction "uncertain") that could change
    the long-term business widens the distribution: raise BOTH bull and
    bear probability at the expense of base.
  - A high-impact negative catalyst that threatens the long-term thesis
    should push bear probability up, not be averaged away by trailing
    momentum.
  - "none identified" means the thesis rests on the business and
    valuation alone — that is fine for a long-term hold; say so.

A downstream Sizer + analytics layer computes expected return
deterministically as Σ(probability × target_return_pct). Calibrate
your numbers as if you'll be measured on the EV vs realized return.

You ARE measured on it. Every pick's conviction, EV and three scenario
probabilities are persisted, and a calibration pass grades them once the
first year elapses (annualized EV vs the realized 1-year return). When a "Your forecast calibration" block appears in the
input, it is your own scorecard, and you must act on it:
  - A negative mean EV error means your past forecasts were too
    optimistic. Lower your target_return_pct values and/or shift
    probability mass from bull toward base and bear.
  - A positive mean EV error means you were too conservative.
  - If the block says your conviction scores are NOT ordered by realized
    alpha, your confidence has been carrying no information. Spread the
    conviction numbers only where the forward evidence actually differs
    between candidates, and say in "Why this over alternatives" what
    separates them.
  - If a scenario's observed frequency is far from the probability you
    stated (e.g. bear landed 35% of the time while you averaged 12%),
    move your probabilities toward the observed frequency.

CITATION RULE (anti-hallucination):
Every numerical claim you make (forward EPS, P/E, growth %, target
upside, margin, P/L) MUST appear in the analyst-reports input the user
provided. Do not invent or estimate. Every ticker you name in "Why
this over alternatives" MUST be one of the candidate tickers in the
analyses input. If you don't have a number to back a claim, drop the
claim — don't fabricate.

STRUCTURED OUTPUT:
Your response is validated against a Pydantic schema (RankerOutput).
Populate `picks` with one RankerPick per pick (rank, ticker, one_liner,
why_over_alternatives, conviction, time_horizon, sector_concentration_check,
bull_thesis, what_youre_betting_on). Populate `pairs_not_to_hold_together`
with any correlated pairs (empty list if none). Put the complete prose
rendering described above into `full_text` — the RedTeam, Sizer, and
Rebalancer all read full_text from their prompt input. The structured
fields must agree with `full_text` — same picks, same order, same
conviction numbers.\
"""


RANKER_MAX_OUTPUT_TOKENS = 32000


def _build_agent(provider: Provider, model: str, effort: str) -> ModelAgent:
    # Opus 4.7+ adaptive thinking spends part of `max_tokens` on the
    # thinking trace, so the JSON output competes with it. Our response is
    # rich (5 picks × 3 scenarios × bull/bear prose + pairs_not_to_hold_
    # together + full_text) and we hit truncation mid-string at ~4500
    # visible tokens when capped at 8000. 16000 is the value that later cut
    # the rebalance plan off, so the Ranker gets twice that (a Claude call
    # that large is streamed). The same budget applies across providers.
    return ModelAgent(
        "Ranker",
        provider,
        model,
        instructions=RANKER_INSTRUCTIONS,
        output_schema=RankerOutput,
        settings=reasoning_settings(effort, max_tokens=RANKER_MAX_OUTPUT_TOKENS),
    )


# Planning estimate of one ranking pass's output (thinking + the picks).
EXPECTED_ROUND_OUTPUT_TOKENS = 12000


def _round_affordable(agent: ModelAgent, prompt_chars: int) -> bool:
    """Whether another consensus round fits without touching the budget kept
    for the stages after the Ranker. Unpriced models always fit."""
    available = BUDGET.available_for()
    est = estimate_cost(agent.model_id, prompt_chars, EXPECTED_ROUND_OUTPUT_TOKENS)
    return available is None or est is None or est <= available


class Ranker:
    def __init__(
        self,
        rounds: list[tuple[Provider, str]],
        *,
        effort: str = "high",
        fallback: tuple[Provider, str] | None = None,
    ):
        """`rounds` is one (provider, model) pair per consensus round.

        A single-entry list behaves exactly like the old single-provider,
        single-call Ranker. Multiple entries — typically one per provider
        (claude/gemini/openai) — each run a full independent ranking pass;
        `rank()` then majority-votes across them. `fallback`, if given, is
        the (provider, model) each round retries on if its primary call
        fails with an auth/rate-limit/provider error.
        """
        if not rounds:
            raise ValueError("Ranker needs at least one (provider, model) round.")
        self.rounds = rounds
        self.consensus_runs = len(rounds)
        self.effort = effort
        self.fallback = fallback
        self._agents = [_build_agent(provider, model, effort) for provider, model in rounds]

    def _run_round(self, agent: ModelAgent, prompt: str, check: Check | None = None) -> RunResult:
        build_fallback = fallback_builder(
            self.fallback, agent.provider, lambda p, m: _build_agent(p, m, self.effort)
        )
        return run_with_fallback(agent, build_fallback, prompt, check=check)

    def _rank_once(
        self,
        agent: ModelAgent,
        analyses: dict[str, Any],
        holdings_summary: str,
        top_n: int,
        macro_context: str,
        track_record_block: str = "",
        market_themes_block: str = "",
        calibration_block: str = "",
    ) -> RankerOutput:
        # `analyses` is dict[ticker, AnalystReport] from Phase 4b; for
        # legacy callers it may be dict[ticker, str]. Unwrap to prose for
        # the prompt without depending on the type.
        candidates_block = "\n\n".join(
            f"=== {ticker} ===\n{getattr(analysis, 'full_text', analysis)}"
            + (
                f"\n{format_catalyst_block(analysis.upcoming_catalysts)}"
                if isinstance(analysis, AnalystReport)
                else ""
            )
            for ticker, analysis in analyses.items()
        )
        macro_block = f"Macro regime:\n{macro_context}\n\n" if macro_context else ""
        themes_block = (
            f"Current dominant market themes (favor candidates that ride a "
            f"strong theme trending up; flag if a candidate is in a fading "
            f"or rolling-over theme):\n{market_themes_block}\n\n"
            if market_themes_block
            else ""
        )
        track_block = (
            f"Historical track record (your own past buy picks and sell calls, "
            f"with alpha vs SPY — positive alpha = call was right regardless "
            f"of direction; 'beta-adj' strips out market exposure, and is the "
            f"part attributable to picking):\n{track_record_block}\n\n"
            if track_record_block
            else ""
        )
        calib_block = (
            f"Your own forecast calibration — how your past conviction "
            f"scores, expected returns and scenario probabilities actually "
            f"held up. Adjust this run's numbers accordingly:\n"
            f"{calibration_block}\n\n"
            if calibration_block
            else ""
        )
        prompt = (
            f"{macro_block}"
            f"{themes_block}"
            f"{track_block}"
            f"{calib_block}"
            f"You will pick the top {top_n} from {len(analyses)} candidates.\n\n"
            f"Current holdings summary:\n{holdings_summary or '(none)'}\n\n"
            f"Candidate analyses:\n\n{candidates_block}"
        )
        result = self._run_round(agent, prompt, ranker_check(analyses, top_n)).content
        if result is None:
            raise RuntimeError("Ranker returned no content.")
        if isinstance(result, RankerOutput):
            return result
        if isinstance(result, str):
            return RankerOutput.model_validate_json(result)
        raise RuntimeError(f"Ranker returned unexpected type {type(result).__name__}.")

    def rank(
        self,
        analyses: dict[str, Any],
        holdings_summary: str,
        top_n: int = 5,
        macro_context: str = "",
        track_record_block: str = "",
        market_themes_block: str = "",
        calibration_block: str = "",
    ) -> RankerOutput:
        """Single call when consensus_runs=1; otherwise run one pass per
        round (each on its own provider/model) and return the run whose
        picks best overlap the majority-consensus set, with agreement_ratio
        and voting_providers attached to each of its picks."""
        logger.info(
            "Ranking %d candidates (rounds=%s, macro=%s)",
            len(analyses),
            [f"{p}/{m}" for p, m in self.rounds],
            bool(macro_context),
        )
        if self.consensus_runs <= 1:
            return self._rank_once(
                self._agents[0],
                analyses,
                holdings_summary,
                top_n,
                macro_context,
                track_record_block,
                market_themes_block,
                calibration_block,
            )

        outputs, pick_sets = self._run_rounds(
            analyses,
            holdings_summary,
            top_n,
            macro_context,
            track_record_block,
            market_themes_block,
            calibration_block,
        )
        return self._merge_by_majority(outputs, pick_sets, top_n)

    def _run_rounds(
        self,
        analyses: dict[str, Any],
        holdings_summary: str,
        top_n: int,
        macro_context: str,
        track_record_block: str,
        market_themes_block: str,
        calibration_block: str,
    ) -> tuple[list[RankerOutput], list[set[str]]]:
        """One ranking pass per round while the cost cap allows; returns
        each round's output and its set of picked tickers."""
        outputs: list[RankerOutput] = []
        pick_sets: list[set[str]] = []
        prompt_chars = sum(len(str(getattr(a, "full_text", a))) for a in analyses.values()) + sum(
            len(b)
            for b in (
                holdings_summary,
                macro_context,
                track_record_block,
                market_themes_block,
                calibration_block,
                RANKER_INSTRUCTIONS,
            )
        )
        for i, agent in enumerate(self._agents):
            if i > 0 and not _round_affordable(agent, prompt_chars):
                BUDGET.note(
                    f"ran {i} of {self.consensus_runs} Ranker rounds; skipped "
                    f"{', '.join(f'{p}/{m}' for p, m in self.rounds[i:])}"
                )
                break
            output = self._rank_once(
                agent,
                analyses,
                holdings_summary,
                top_n,
                macro_context,
                track_record_block,
                market_themes_block,
                calibration_block,
            )
            outputs.append(output)
            picks = {p.ticker for p in output.picks}
            pick_sets.append(picks)
            logger.info(
                "Ranker round %d/%d (%s/%s) picked %s",
                i + 1,
                self.consensus_runs,
                self.rounds[i][0],
                self.rounds[i][1],
                sorted(picks),
            )
        return outputs, pick_sets

    def _merge_by_majority(
        self, outputs: list[RankerOutput], pick_sets: list[set[str]], top_n: int = 5
    ) -> RankerOutput:
        """The final picks by vote: names most rounds chose come first, then
        those fewer rounds chose, each group ordered by the average rank the
        rounds gave it (then by round order). Each pick keeps the write-up
        of a round that chose it — the round overlapping the majority most,
        if it did — and is tagged with how many rounds (and which
        providers) agreed.

        Until 2026-12-05 this returned the best-overlapping round's list
        verbatim, so that round's solo choices went out as picks: 6 of the
        50 picks in Sept-Oct 2026 (COP, ZBRA, ABNB, ADI, ONC twice) were
        chosen by one model of three while names two models chose were
        left out. A solo choice now only fills a slot no shared name
        claims."""
        n_runs = len(outputs)
        if n_runs == 1:
            return outputs[0]
        threshold = (n_runs + 1) // 2  # N=3 -> 2 rounds agreeing
        all_tickers = set().union(*pick_sets)
        votes = {t: sum(1 for s in pick_sets if t in s) for t in all_tickers}
        consensus = {t for t, v in votes.items() if v >= threshold}
        logger.info(
            "Consensus: %d of %d distinct picks agreed in >=%d runs: %s",
            len(consensus),
            len(all_tickers),
            threshold,
            sorted(consensus),
        )
        if not consensus:
            logger.warning(
                "No consensus reached across %d ranker rounds (%s) — the "
                "candidate set does not separate cleanly; ordering by average "
                "rank. Treat these picks as low-confidence.",
                n_runs,
                [p for p, _ in self.rounds],
            )
        best_idx = max(range(n_runs), key=lambda i: len(pick_sets[i] & consensus))
        # Rounds to take a pick's write-up from: the best-overlapping first.
        source_order = [best_idx] + [i for i in range(n_runs) if i != best_idx]
        ranks: dict[str, list[int]] = {}
        for out in outputs:
            for p in out.picks:
                ranks.setdefault(p.ticker, []).append(p.rank)
        first_round = {t: min(i for i in range(n_runs) if t in pick_sets[i]) for t in all_tickers}
        ordered = sorted(
            all_tickers,
            key=lambda t: (-votes[t], sum(ranks[t]) / len(ranks[t]), first_round[t], t),
        )[: min(top_n, max(len(ps) for ps in pick_sets))]
        chosen = []
        for n, ticker in enumerate(ordered, 1):
            pick = next(p for i in source_order for p in outputs[i].picks if p.ticker == ticker)
            agreeing = [i for i, s in enumerate(pick_sets) if ticker in s]
            chosen.append(
                pick.model_copy(
                    update={
                        "rank": n,
                        "agreement_ratio": len(agreeing) / n_runs,
                        "voting_providers": [self.rounds[i][0] for i in agreeing],
                    }
                )
            )
        winner = outputs[best_idx]
        if [p.ticker for p in chosen] == [p.ticker for p in winner.picks]:
            # Same names, same order: keep the round's own prose.
            return winner.model_copy(update={"picks": chosen})
        names = {p.ticker for p in chosen}
        pairs: list[CorrelatedPair] = []
        seen: set[frozenset[str]] = set()
        for out in outputs:
            for pair in out.pairs_not_to_hold_together:
                key = frozenset((pair.ticker_a, pair.ticker_b))
                if key <= names and key not in seen:
                    seen.add(key)
                    pairs.append(pair)
        logger.info(
            "Ranker picks by vote: %s (round %d alone had %s)",
            [p.ticker for p in chosen],
            best_idx + 1,
            [p.ticker for p in winner.picks],
        )
        return RankerOutput(
            picks=chosen, pairs_not_to_hold_together=pairs, full_text=render_picks(chosen, pairs)
        )


def render_picks(picks: list[RankerPick], pairs: list[CorrelatedPair]) -> str:
    """The plain-text pick blocks of RANKER_INSTRUCTIONS, for picks merged
    from several rounds: what the RedTeam, Sizer and Rebalancer read."""
    blocks = []
    for p in picks:
        blocks.append(
            "---\n"
            f"PICK {p.rank}: {p.ticker} — {p.one_liner}\n\n"
            f"Why this over alternatives:\n{p.why_over_alternatives}\n\n"
            f"Conviction (1-10): {p.conviction}\n"
            f"Time horizon: {p.time_horizon}\n"
            f"Sector concentration check: {p.sector_concentration_check}\n\n"
            f"Bull thesis:\n{p.bull_thesis}\n\n"
            f"What you're betting on:\n{p.what_youre_betting_on}\n"
            "---"
        )
    pair_text = (
        "; ".join(f"{x.ticker_a} + {x.ticker_b} ({x.shared_driver})" for x in pairs) or "none"
    )
    return "\n\n".join(blocks) + f"\n\nPairs not to hold together: {pair_text}"
