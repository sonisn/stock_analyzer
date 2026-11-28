"""The filing reader's library side: a filing's MD&A and risk-factor
sections (foreign filers' exhibits included) and storing a read in
filing_facts. Used by `read-filings` (cli/filings.py) and the evening
holding-filing alert (reporting/filing_alert.py)."""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlmodel import col, select

from ..data.sec_edgar import exhibit_sections, filing_sections
from ..db.session import get_session
from ..db.tables import FilingFacts
from ..serialization import dumps_compact
from .filing_reader import SECTION_CHARS, FilingRead

KEEP = {"A": 2, "B": 2}


def foreign_aware_sections(filing: dict[str, Any], text: str) -> dict[str, str]:
    """The filing's MD&A and risk factors. A 40-F's are exhibits, so those
    come first; a 20-F or 10-K without them in the main document tries
    its exhibits too (a 20-F filer's annual report is often one)."""
    form = filing["form"]
    if form == "40-F":
        found = exhibit_sections(filing, max_chars=SECTION_CHARS)
        return found or filing_sections(text, form, max_chars=SECTION_CHARS)
    sections = filing_sections(text, form, max_chars=SECTION_CHARS)
    if "mda" not in sections and form != "10-Q":
        sections = {**exhibit_sections(filing, max_chars=SECTION_CHARS), **sections}
    return sections


def store(db: str, read: FilingRead, *, tier: str, today: date) -> None:
    f = read.filing
    with get_session(db) as session:
        session.merge(
            FilingFacts(
                accession=f["accession"],
                ticker=f["ticker"],
                tier=tier,
                form=f["form"],
                filed_on=f["filed_on"],
                period_end=f.get("period_end"),
                url=f["url"],
                read_on=today.isoformat(),
                reader_model=read.reader_model,
                provider=read.provider,
                facts=dumps_compact(read.facts) if read.facts is not None else "",
                quotes_checked=read.quotes_checked,
                quotes_found=read.quotes_found,
                flagged=read.flagged,
                flag_reasons="; ".join(read.flag_reasons),
                escalated_from=read.escalated_from,
                cost_usd=round(read.cost_usd, 6),
                risk_kept=(f.get("risk_change") or {}).get("kept"),
                risk_cosine=(f.get("risk_change") or {}).get("cosine"),
            )
        )
        session.flush()
        rows = session.exec(
            select(FilingFacts)
            .where(FilingFacts.ticker == f["ticker"])
            .order_by(col(FilingFacts.filed_on).desc())
        ).all()
        for old in rows[KEEP.get(tier, 1) :]:
            session.delete(old)
