"""Each pick's forecast (conviction, EV, horizon, scenarios) read from the
Ranker's structured output, as run_records stores it."""

from __future__ import annotations

from typing import Any


def pick_forecasts(ranker_output: object) -> dict[str, dict[str, Any]]:
    """Per-ticker forecast extracted from the structured ranker output.

    Returns {ticker: {conviction, ev_pct, time_horizon, scenarios,
    agreement_ratio, voting_providers}} where `scenarios` is a list of
    plain dicts ready for the repository layer. EV is computed by the same
    deterministic helper the report and Sizer use, so the stored number is
    exactly the one the pipeline acted on. `agreement_ratio`/
    `voting_providers` are the Ranker's multi-provider consensus vote for
    this pick (None on single-round runs).
    """
    from ..schemas.llm import RankerOutput, expected_return_pct

    if not isinstance(ranker_output, RankerOutput):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for pick in ranker_output.picks:
        out[pick.ticker] = {
            "conviction": pick.conviction,
            "ev_pct": expected_return_pct(pick),
            "time_horizon": pick.time_horizon,
            "scenarios": [
                {
                    "label": s.label,
                    "probability": s.probability,
                    "target_return_pct": s.target_return_pct,
                }
                for s in pick.scenarios
            ],
            "agreement_ratio": pick.agreement_ratio,
            "voting_providers": pick.voting_providers,
        }
    return out
