"""Imports go one way: lower layers never import higher ones.

  schemas < db < data < ml, agents < discover < reporting < cli

A lower module importing a higher one is how cycles start, and why so many
imports had to be hidden inside functions. The ones below predate this
test; each names why it is tolerated. Don't add to the list: move the shared
code down a layer instead.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
RANK = {"schemas": 0, "db": 1, "data": 2, "ml": 3, "agents": 3, "discover": 4, "reporting": 5,
        "cli": 6}  # fmt: skip

KNOWN = {
    # Email transport, shared by every job that sends.
    ("discover/rebalance_persist", "reporting.smtp"),
    # Reconciliation of overlapping fundamentals feeds is run while fetching.
    ("data/fundamentals", "discover.stages.data_reconciliation"),
    ("data/insider_selling", "discover.universe"),
    # The factor study and model read the screen's own scoring.
    ("ml/factor_study", "discover"),
    ("ml/ranker_model", "discover.screen"),
    ("data/technical_indicators", "ml.features"),
    ("agents/portfolio", "discover.stock_facts"),
    ("data/filing_evidence", "agents.filing_reader"),
    # Retention re-labels outcomes and prunes the bar store it manages.
    ("db/retention", "data.bar_store"),
    ("db/retention", "ml.labels"),
}


def _module(p: Path) -> list[str]:
    parts = list(p.relative_to(SRC).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def upward_imports() -> set[tuple[str, str]]:
    out = set()
    for p in SRC.rglob("*.py"):
        me = _module(p)
        layer = me[1] if len(me) > 1 else None
        if layer not in RANK:
            continue
        pkg = me if p.name == "__init__.py" else me[:-1]
        for n in ast.walk(ast.parse(p.read_text())):
            if not isinstance(n, ast.ImportFrom):
                continue
            base = pkg[: len(pkg) - (n.level - 1)] if n.level else []
            target = [*base, *((n.module or "").split(".") if n.module else [])]
            upward = (
                len(target) > 1
                and target[0] == "stock_analyzer"
                and target[1] in RANK
                and RANK[target[1]] > RANK[layer]
            )
            if upward:
                out.add(("/".join(me[1:]), ".".join(target[1:])))
    return out


def test_no_new_upward_imports():
    new = upward_imports() - KNOWN
    assert not new, "lower layer imports a higher one: " + ", ".join(
        f"{a} -> {b}" for a, b in sorted(new)
    )


def test_the_known_list_shrinks_when_one_is_fixed():
    stale = KNOWN - upward_imports()
    assert not stale, "fixed — remove from KNOWN: " + ", ".join(f"{a} -> {b}" for a, b in stale)
