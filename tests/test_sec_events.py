"""SEC event filings (data/sec_events, reporting/filing_alert): parsing,
the 13D index scan, alert thresholds and the email — no network."""

from __future__ import annotations

import json
from datetime import date

import pytest

from stock_analyzer.data import sec_events as se
from stock_analyzer.reporting import filing_alert as fa

from .test_filing_reader import _client

TODAY = date(2026, 9, 28)

FORM_144 = """<edgarSubmission><formData><issuerInfo>
<nameOfPersonForWhoseAccountTheSecuritiesAreToBeSold>H&amp;S INVESTMENTS I LP</nameOfPersonForWhoseAccountTheSecuritiesAreToBeSold>
<relationshipsToIssuer><relationshipToIssuer>Chairman</relationshipToIssuer></relationshipsToIssuer>
</issuerInfo><securitiesInformation><noOfUnitsSold>70218</noOfUnitsSold>
<aggregateMarketValue>25000000.00</aggregateMarketValue><noOfUnitsOutstanding>4773629865</noOfUnitsOutstanding>
<approxSaleDate>09/23/2026</approxSaleDate></securitiesInformation>
<securitiesToBeSold><natureOfAcquisitionTransaction>Restricted Stock Units</natureOfAcquisitionTransaction></securitiesToBeSold>
</formData></edgarSubmission>"""

FORM_13D = """<edgarSubmission><formData><coverPageHeader><issuerInfo><issuerCIK>0000111111</issuerCIK>
<issuerName>Target Co</issuerName></issuerInfo></coverPageHeader>
<reportingPersons><reportingPersonInfo><reportingPersonName>Elliott Investment Management L.P.</reportingPersonName>
<percentOfClass>5.8</percentOfClass></reportingPersonInfo></reportingPersons>
<items1To7><item4><transactionPurpose>The Reporting Person intends to seek board representation.</transactionPurpose></item4></items1To7>
</formData></edgarSubmission>"""


def test_form_144_fields_are_parsed_and_unescaped():
    got = se.parse_planned_sale(FORM_144)
    assert got["seller"] == "H&S INVESTMENTS I LP" and got["relationship"] == "Chairman"
    assert got["value_usd"] == 25_000_000 and got["shares"] == 70218
    assert got["pct_of_outstanding"] == 0.001 and got["acquired_as"] == "Restricted Stock Units"


def test_13d_fields_and_issuer():
    got = se.parse_13d(FORM_13D)
    assert got["holders"] == ["Elliott Investment Management L.P."] and got["percent"] == 5.8
    assert got["issuer_cik"] == 111111 and "board representation" in got["purpose"]


def test_daily_index_returns_each_listed_party(monkeypatch):
    index = "\n".join(
        [
            "Form Type   Company Name   CIK   Date Filed  File Name",
            "SCHEDULE 13D/A   Elliott Investment Management L.P.   1791786   20260921   edgar/data/1791786/0000950142-26-000001.txt",
            "SCHEDULE 13D/A   Target Co   111111   20260921   edgar/data/111111/0000950142-26-000001.txt",
            "SCHEDULE 13D/A   Unlisted Holding   999   20260921   edgar/data/999/0000950142-26-000002.txt",
            "10-K   Target Co   111111   20260921   edgar/data/111111/0000950142-26-000003.txt",
        ]
    )
    monkeypatch.setattr(se.HTTP, "get", lambda url: type("R", (), {"text": index})())
    monkeypatch.setattr(se, "load_ticker_cik_map", lambda: {"TGT": 111111, "OTHER": 222})
    got = se.thirteen_d_targets(date(2026, 9, 21), {"TGT", "OTHER"})
    assert [(g["ticker"], g["accession"], g["holders"]) for g in got] == [
        ("TGT", "0000950142-26-000001", ["Elliott Investment Management L.P."])
    ]


COMPANY_INDEX = "\n".join(
    [
        "Description:           Daily Index of EDGAR Dissemination Feed by Company Name",
        "Company Name                                                  Form Type   CIK",
        "      Date Filed  File Name",
        "-" * 60,
        "Elliott Investment Management L.P.                            SCHEDULE 13D/A   1791786     20261207    edgar/data/1791786/0000950142-26-000001.txt",
        # A name that fills its column leaves one space before the form.
        "Target Co With A Name Long Enough To Fill The Whole Column XY SCHEDULE 13D/A   111111      20261207    edgar/data/111111/0000950142-26-000001.txt",
        "Target Co                                                     10-K             111111      20261207    edgar/data/111111/0000950142-26-000003.txt",
    ]
)


def _edgar(monkeypatch, files: dict[str, str]):
    """HTTP.get answering from `files` by name, 403 (as EDGAR does) otherwise."""
    from stock_analyzer.http_client import ClientError

    def get(url):
        name = url.rsplit("/", 1)[-1]
        if name not in files:
            raise ClientError(f"403 {url}", status=403, url=url)
        text = files[name]
        return type("R", (), {"text": text, "json": lambda self: json.loads(text)})()

    monkeypatch.setattr(se.HTTP, "get", get)
    monkeypatch.setattr(se, "load_ticker_cik_map", lambda: {"TGT": 111111, "OTHER": 222})


def test_company_index_is_read_when_form_index_is_gone(monkeypatch):
    # EDGAR published only company.idx (and index.json) from 2026-12-07.
    _edgar(monkeypatch, {"company.20261207.idx": COMPANY_INDEX})
    got = se.thirteen_d_targets(date(2026, 12, 7), {"TGT"})
    assert [(g["ticker"], g["form"], g["accession"], g["holders"]) for g in got] == [
        ("TGT", "SCHEDULE 13D/A", "0000950142-26-000001", ["Elliott Investment Management L.P."])
    ]


def test_a_day_without_a_readable_index_is_an_error_only_on_a_working_day(monkeypatch):
    listing = json.dumps(
        {"directory": {"item": [{"name": "index.20261208.json"}, {"name": "company.20261204.idx"}]}}
    )
    _edgar(monkeypatch, {"index.json": listing})
    # Files for the day, none readable: the index moved.
    with pytest.raises(se.DailyIndexMissing, match=r"index\.20261208\.json"):
        se.thirteen_d_targets(date(2026, 12, 8), {"TGT"})
    # Nothing at all for the day: a holiday, or not out yet. And weekends.
    assert se.thirteen_d_targets(date(2026, 12, 9), {"TGT"}) == []
    assert se.thirteen_d_targets(date(2026, 12, 5), {"TGT"}) == []


def test_activist_scan_fails_loudly_for_a_past_day_not_tonight(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")

    def targets(day, tickers):
        if day >= date(2026, 12, 9):
            raise se.DailyIndexMissing(f"no index for {day}")
        return []

    monkeypatch.setattr(se, "thirteen_d_targets", targets)
    c = _client(tmp_path, [])
    # Tonight's index not out yet: fine.
    assert fa.activist_scan(c, db, {"TGT"}, today=date(2026, 12, 9), model="x/m") == []
    with pytest.raises(se.DailyIndexMissing, match=r"1 day\(s\)"):
        fa.activist_scan(c, db, {"TGT"}, today=date(2026, 12, 10), model="x/m")


def _filing(ticker, form, acc, cik=111111):
    return {
        "ticker": ticker,
        "cik": cik,
        "accession": acc,
        "form": form,
        "filed_on": "2026-09-25",
        "items": [],
        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/xsl/primary_doc.xml",
    }


def test_small_planned_sales_are_recorded_not_alerted(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    small = FORM_144.replace("25000000.00", "400000.00")
    monkeypatch.setattr(fa, "primary_xml", lambda f: small if f["accession"] == "s" else FORM_144)
    c = _client(tmp_path, [])
    assert fa.read_event(c, db, _filing("AVGO", "144", "s"), model="x/m", today=TODAY) is None
    big = fa.read_event(c, db, _filing("AVGO", "144", "b"), model="x/m", today=TODAY)
    assert big and "plans to sell 70,218 shares, $25.0M" in fa.filing_block(big)
    assert "s" in fa._seen(db)  # recorded, so not fetched again


def test_a_13d_is_kept_for_the_issuer_only_and_classified(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(fa, "primary_xml", lambda f: FORM_13D)
    read = {
        "stance": "activist",
        "headline": "Elliott seeks board seats",
        "demands": "board",
        "quote": "",
    }
    c = _client(tmp_path, [(json.dumps(read), 0.001)])
    # The index row for the holder's own listed company is not the target.
    assert (
        fa.read_event(
            c, db, _filing("EHLD", "SCHEDULE 13D", "x", cik=222), model="x/m", today=TODAY
        )
        is None
    )
    item = fa.read_event(c, db, _filing("TGT", "SCHEDULE 13D", "y"), model="x/m", today=TODAY)
    assert item and "Elliott seeks board seats" in fa.filing_block(item)
    assert fa.subject_part(item) == "TGT activist stake"
    assert fa.activist_targets(db, today=TODAY) == ["TGT"]


def test_an_offering_says_what_is_sold_and_the_dilution(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(
        fa, "fetch_filing_text", lambda url: "We may offer up to $1,000,000,000 of common stock."
    )
    monkeypatch.setattr(
        fa,
        "shares_change",
        lambda cik, today: {"latest": 186e6, "year_ago": 147.6e6, "change_pct": 26.0},
    )
    offering = {
        "security": "common",
        "at_the_market": True,
        "amount_usd_millions": 1000,
        "headline": "$1B at-the-market program",
        "quote": "We may offer up to $1,000,000,000 of common stock.",
    }
    c = _client(tmp_path, [(json.dumps(offering), 0.002)])
    item = fa.read_event(c, db, _filing("OKLO", "424B5", "o"), model="x/m", today=TODAY)
    assert item is not None
    block = fa.filing_block(item)
    assert "common (at-the-market program), $1.00B" in block
    assert "Shares outstanding +26.0% in a year" in block


# The shape of a real Form 12b-25 (NVDA's, 2026-12-04): Part II quotes
# "Part III of this form" before the narrative itself.
NT_10Q = """PART II - RULES 12b-25(b) AND (c)
(a) | The reason described in reasonable detail in Part III of this form could not be eliminated
PART III - NARRATIVE
State below in reasonable detail why Forms 10-K, 20-F, 11-K, 10-Q, 10-D, N-CEN, N-CSR, or the
transition report or portion thereof, could not be filed within the prescribed time period.
XYZ Corp is unable to file its Form 10-Q on time because its Audit Committee is investigating
revenue recognition. It identified a material weakness in internal control.
PART IV - OTHER INFORMATION
(1) Name and telephone number of person to contact in regard to this notification"""

REASON = (
    "XYZ Corp is unable to file its Form 10-Q on time because its Audit Committee is "
    "investigating revenue recognition. It identified a material weakness in internal control."
)


def test_a_late_filing_notice_gives_its_reason_without_a_model():
    assert se.late_filing_reason(NT_10Q) == REASON
    assert se.late_filing_reason("PART II only, no narrative") is None
    long = se.late_filing_reason(NT_10Q.replace("It identified", "detail " * 600 + "It identified"))
    assert long is not None and long.endswith(" …") and len(long) <= se.LATE_REASON_CHARS + 2


def test_late_filing_needs_no_model_and_shows_its_reason(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    monkeypatch.setattr(fa, "fetch_filing_text", lambda url: NT_10Q)
    c = _client(tmp_path, [])
    item = fa.read_event(c, db, _filing("XYZ", "NT 10-Q", "n"), model="x/m", today=TODAY)
    assert item is not None and item["facts"]["reason"] == REASON
    block = fa.filing_block(item)
    assert "cannot file its report on time" in block and "The reason it gives:" in block
    assert "material weakness in internal control" in block
    assert c._http.bodies == []  # ty: ignore[unresolved-attribute]
    # Without a narrative it still alerts, and points at the notice.
    monkeypatch.setattr(fa, "fetch_filing_text", lambda url: None)
    bare = fa.read_event(c, db, _filing("XYZ", "NT 10-Q", "m"), model="x/m", today=TODAY)
    assert bare is not None and "Read the notice for the reason" in fa.filing_block(bare)


def test_the_deciders_get_a_holdings_sec_notices(tmp_path, monkeypatch):
    """NVDA was reviewed HOLD on 2026-12-08 without its NT 10-Q of Dec 4:
    these notices reached only the evening email and the dashboard."""
    from stock_analyzer.agents import filing_reader as fr
    from stock_analyzer.cli import filings
    from stock_analyzer.data import filing_evidence as fe
    from stock_analyzer.db.session import get_session
    from stock_analyzer.db.tables import EightKAlert, SecEvent
    from stock_analyzer.discover.rebalance_holdings import build_holding_review_payloads

    from .test_filing_reader import FACTS_OK, FILING

    db = str(tmp_path / "t.db")
    monkeypatch.setattr(fa, "fetch_filing_text", lambda url: NT_10Q)
    c = _client(tmp_path, [])
    fa.read_event(c, db, {**_filing("XYZ", "NT 10-Q", "nt"), "filed_on": "2026-09-20"}, model="x/m", today=TODAY)  # fmt: skip

    def sale(acc, filed_on, value, alerted=True):
        facts = {"seller": f"S-{acc}", "relationship": "Officer", "value_usd": value,
                 "sale_date": filed_on, "acquired_as": "RSU"}  # fmt: skip
        return SecEvent(accession=acc, ticker="XYZ", form="144", kind="planned_sale",
                        filed_on=filed_on, facts=json.dumps(facts), alerted=alerted)  # fmt: skip

    with get_session(db) as session:
        session.add(sale("s1", "2026-09-10", 2e6))
        session.add(sale("s2", "2026-09-15", 5e6))
        session.add(sale("s3", "2026-09-16", 1e5, alerted=False))  # under the alert bar
        session.add(sale("s0", "2026-05-01", 9e6))  # older than SEC_EVENT_DAYS
        summary = json.dumps({"headline": "CFO resigns", "what_happened": "The CFO left."})
        session.add(EightKAlert(accession="k1", ticker="XYZ", filed_on="2026-09-18",
                                items="5.02,9.01", summary=summary))  # fmt: skip
        session.add(EightKAlert(accession="k2", ticker="XYZ", filed_on="2026-09-19",
                                items="2.02,9.01", summary=summary))  # fmt: skip
        session.commit()
    # The late 10-Q, filed and read since.
    late = {**FILING, "ticker": "XYZ", "form": "10-Q", "accession": "q", "filed_on": "2026-09-25"}
    filings.store(db, fr.FilingRead(filing=late, reader_model="x/m", facts=FACTS_OK), tier="A",
                  today=TODAY)  # fmt: skip

    got = fe.sec_event_notices(db, ["xyz", "NONE"], today=TODAY)
    assert set(got) == {"XYZ"}
    assert [(n["filed_on"], n["event"]) for n in got["XYZ"]] == [
        ("2026-09-20", "late-filing notice"),
        ("2026-09-18", "8-K: executive change"),  # results alone is `earnings_release`
        ("2026-09-15", "planned insider sales (Form 144)"),
    ]
    late_notice, eightk, sales = got["XYZ"]
    assert late_notice["detail"] == REASON
    assert (
        late_notice["since"] == "the late 10-Q, filed 2026-09-25, has since been read (sec_filing)"
    )
    assert eightk["detail"] == "CFO resigns — The CFO left."
    assert sales["detail"] == (
        "2 planned sales worth $7.0M since 2026-09-10; the largest S-s2 (Officer), $5.0M, "
        "acquired as RSU"
    )
    # A late filing survives the per-stock cap however many newer notices there are.
    monkeypatch.setattr(fe, "SEC_EVENTS_PER_STOCK", 1)
    assert [n["event"] for n in fe.sec_event_notices(db, ["XYZ"], today=TODAY)["XYZ"]] == [
        "late-filing notice"
    ]
    payloads = build_holding_review_payloads(
        positions={"XYZ": {"avg_buy_price": 10.0, "units": 1, "cost_basis": 10.0}},
        fund={}, tech={"XYZ": {"price": 9.0}}, rfs={}, insider_selling={}, finnhub_signals={},
        eps_revisions={}, position_splits={}, account_meta={}, tax_lots_raw={}, share_trades={},
        holdings_quarterly_mda={}, holdings_peers={}, holdings_transcripts={}, news={},
        risk_factors_chars=10, quarterly_mda_chars=10, transcript_chars=10,
        sec_events=got,
    )  # fmt: skip
    assert payloads["XYZ"]["sec_events"] == got["XYZ"]


def test_dashboard_sec_highlights_carry_pack_release_and_events(tmp_path, monkeypatch):
    from stock_analyzer.agents import filing_reader as fr
    from stock_analyzer.cli import filings
    from stock_analyzer.cli.dashboard import _sec_highlights
    from stock_analyzer.dashboard_page import render_page

    from .test_filing_reader import FACTS_OK, FILING

    db = str(tmp_path / "t.db")
    filings.store(
        db, fr.FilingRead(filing=FILING, reader_model="x/m", facts=FACTS_OK), tier="A", today=TODAY
    )
    c = _client(tmp_path, [])
    monkeypatch.setattr(fa, "fetch_filing_text", lambda url: None)
    fa.read_event(c, db, _filing("ABC", "NT 10-Q", "n"), model="x/m", today=TODAY)
    sec = _sec_highlights(db, ["ABC", "NONE"], today=TODAY)
    assert set(sec) == {"ABC"}
    assert sec["ABC"]["pack"]["tone"] == "positive"
    assert sec["ABC"]["events"][0]["kind"] == "late-filing notice"
    assert "cannot file its report on time" in sec["ABC"]["events"][0]["lines"][0]
    page = render_page(
        {
            "holdings": [],
            "record": {"rows": 0, "tickers": 0, "first": "", "last": ""},
            "latest_run": 1,
            "generated": "2026-09-28",
            "holdings_ok": True,
            "ibd": {},
            "sec": sec,
        }
    )
    assert "SEC events on your holdings" in page and "late-filing notice" in page
