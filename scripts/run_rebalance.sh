#!/usr/bin/env bash
# Cron entry point; see run_job.sh. Quarterly rebalance plan, emailed: the
# first Saturday of Jan/Apr/Jul/Oct (cron fires on days 1-7 of those months;
# this script lets only the Saturday through). It only suggests trades.
#
# Scheduled since 2026-12-05: no rebalance had run since Oct 7, so the 25%
# core chosen on Oct 21 never started and the correlated-group cap on new
# buys (it acts inside a rebalance) never applied.
#
# A scheduled run is capped at REBALANCE_CRON_MAX_COST_USD (default $10):
# a run has cost ~$3-5 across Claude, Gemini and OpenAI.
if [ "$(TZ=America/New_York date +%u)" != "6" ]; then
    exit 0
fi
export DISCOVER_MAX_COST_USD="${REBALANCE_CRON_MAX_COST_USD:-10}"
exec "$(dirname "${BASH_SOURCE[0]}")/run_job.sh" rebalance uv run rebalance-portfolio
