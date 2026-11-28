"""LLM_MODE routes the main pipeline stages; the Astra discount is dated.
No LLM calls."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from stock_analyzer.config import Settings
from stock_analyzer.usage import price_for


def test_claude_mode_is_the_default():
    s = Settings()
    assert s.llm_mode == "claude"
    assert s.stage("opus") == ("claude", s.discover_opus_model)
    assert s.stage("sonnet") == ("claude", s.discover_sonnet_model)
    assert s.stage("haiku") == ("claude", s.discover_haiku_model)
    assert (s.llm_provider, s.llm_model) == ("claude", "claude-haiku-5-5")


def test_openai_mode_moves_every_stage_and_the_helpers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_MODE", "openai")
    s = Settings()
    assert s.stage("opus") == ("openai", s.discover_openai_model)
    assert s.stage("sonnet") == ("openai", s.discover_openai_model)
    assert s.stage("haiku") == ("openai", s.openai_light_model)
    assert (s.llm_provider, s.llm_model) == ("openai", s.openai_light_model)
    # Claude stays a Ranker vote and the fallback.
    assert ("claude", s.discover_opus_model) in s.resolve_ranker_rounds()
    assert (s.discover_fallback_provider, s.resolve_fallback_model()) == (
        "claude",
        s.discover_opus_model,
    )


def test_openai_mode_keeps_explicit_helper_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_MODE", "OpenAI")
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("OPENAI_LIGHT_MODEL", "gpt-6-luna")
    s = Settings()
    assert (s.llm_provider, s.llm_model) == ("claude", "claude-haiku-5-5")
    assert s.stage("haiku") == ("openai", "gpt-6-luna")


def test_openai_mode_helpers_take_the_light_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_MODE", "openai")
    monkeypatch.setenv("OPENAI_LIGHT_MODEL", "gpt-6-luna")
    assert Settings().llm_model == "gpt-6-luna"


def test_astra_is_half_price_until_the_offer_ends():
    before = datetime(2027, 1, 15, 17, 59, tzinfo=UTC)  # 09:59 PT
    after = datetime(2027, 1, 15, 18, 0, tzinfo=UTC)  # 10:00 PT
    assert price_for("gpt-6.2-astra", now=before) == (4.0, 20.0)
    assert price_for("gpt-6.2-astra", now=after) == (8.0, 40.0)
    # The offer is for 6.2-Astra only.
    assert price_for("gpt-6.2-astra-pro", now=before) == (8.0, 40.0)
