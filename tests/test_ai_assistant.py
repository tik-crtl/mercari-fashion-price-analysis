"""AI assistant: prompts are filled from results/, the LangChain chain runs, and the log works."""
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from mercari_price import ai_assistant as ai

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_every_prompt_is_filled_with_real_numbers():
    ctx = ai.load_context(RESULTS)
    for d in ai.DECISIONS:
        q = ai.build_prompt(d, ctx)
        assert "{" not in q and "Question:" in q


def test_chain_returns_text():
    llm = FakeListChatModel(responses=["Keep 'Unknown' as its own category."])
    assert ai.ask(llm, "test question") == "Keep 'Unknown' as its own category."


def test_log_keeps_one_entry_per_decision(tmp_path):
    log = tmp_path / "ai.json"
    ai.save_interaction(log, "outliers", "q", "a1", "Accepted", "ok", "fake")
    ai.save_interaction(log, "missing_brand", "q", "a2", "Modified", "changed", "fake")
    ai.save_interaction(log, "outliers", "q", "a3", "Rejected", "no", "fake")
    entries = ai.load_log(log)
    assert [e["decision"] for e in entries] == ["missing_brand", "outliers"]
    assert entries[1]["verdict"] == "Rejected"
    with pytest.raises(ValueError):
        ai.save_interaction(log, "outliers", "q", "a", "Maybe", "x", "fake")
