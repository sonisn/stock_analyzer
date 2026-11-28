from datetime import date

from stock_analyzer.reporting import email_kit as kit
from stock_analyzer.reporting.html import report_page


def test_page_has_one_shell_header_and_escapes():
    out = kit.page("A & B", "<p>x</p>", kicker="Alert", chips=[kit.pill("2 drops", *kit.RED)],
                   day=date(2026, 11, 27), boxed=False)  # fmt: skip
    assert out.startswith("<!doctype html>") and "<title>A &amp; B</title>" in out
    assert "Alert · Friday, November 27" in out and "2 drops" in out
    assert "<style>" not in out  # no class rules unless asked
    assert "border-radius:12px" not in out  # unboxed: no outer panel


def test_report_page_keeps_report_css_on_a_panel():
    out = report_page("Tax planner — 2026", "<h2>Realized</h2>")
    assert "<style>" in out and "table.health th" in out
    assert "border-radius:12px" in out and "Tax planner — 2026</div>" in out


def test_signed_pct_colours_and_blank_for_none():
    assert kit.signed_pct(None) == ""
    assert kit.GREEN[0] in kit.signed_pct(1.25) and "+1.2%" in kit.signed_pct(1.25)
    assert kit.RED[0] in kit.signed_pct(-3)
