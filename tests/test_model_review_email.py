from datetime import date

from stock_analyzer.cli.model_review import Section, _section, plain_text, render_html

REPORT = (
    "Forward-return model — 21-day horizon, population=sp500, label=beta_adj\n"
    "  model                  IC +0.0123  IR +0.15  t +1.20  hit 54%  Q5-Q1 +0.40%\n"
    "  screen trend score     IC +0.0150  IR +0.18  t +1.50  hit 55%  Q5-Q1 +0.55%"
)


def test_section_captures_output_and_failure() -> None:
    ok = _section("ok", lambda: print("hello"))
    assert (ok.text, ok.failed) == ("hello", False)
    bad = _section("bad", lambda: 1 / 0)
    assert bad.failed and "ZeroDivisionError" in bad.text


def test_html_keeps_columns_and_escapes() -> None:
    sections = [
        Section("1. Candidate outcomes", "New candidate outcomes labeled: 1401", False),
        Section("2. Shadow model retrain", REPORT, False),
        Section("4. Screen <score>", "FAILED:\nTraceback ...", True),
    ]
    facts = {
        "accepted": False,
        "model_ic": 0.0123,
        "model_t": 1.2,
        "baseline_ic": 0.015,
        "shadow_ic": 0.021,
        "shadow_windows": 3,
        "labeled": 1401,
    }
    out = render_html(
        "Model review Dec-01: model still in shadow", sections, facts, day=date(2026, 12, 1)
    )
    assert out.startswith("<!doctype html>")
    assert "Still in shadow" in out and "1 section(s) failed" in out
    assert "white-space:pre" in out
    assert "  model                  IC +0.0123" in out  # spacing preserved inside <pre>
    assert "Screen &lt;score&gt;" in out
    assert "too few to judge yet" in out
    assert "== 1. Candidate outcomes ==" in plain_text(sections)


def test_html_when_retrain_failed() -> None:
    out = render_html(
        "s", [Section("2. x", "FAILED:\nboom", True)], {"accepted": None}, day=date(2026, 12, 1)
    )
    assert "Retrain failed" in out
