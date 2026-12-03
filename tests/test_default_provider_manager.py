import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shelfsentinel.llm import gemini, provider_manager


def test_default_provider_manager_uses_gemini_without_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    gemini_client = object()
    monkeypatch.setattr(gemini, "Gemini", lambda: gemini_client)

    manager = provider_manager.create_default_provider_manager()

    assert [provider.name for provider in manager.providers] == ["gemini"]
    assert manager.providers[0].client is gemini_client


def test_default_provider_manager_adds_groq_after_gemini_when_configured(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    gemini_client, groq_client = object(), object()
    monkeypatch.setattr(gemini, "Gemini", lambda: gemini_client)
    monkeypatch.setitem(
        sys.modules,
        "shelfsentinel.llm.groq_api",
        type("GroqApiModule", (), {"GroqApi": lambda: groq_client}),
    )

    manager = provider_manager.create_default_provider_manager()

    assert [provider.name for provider in manager.providers] == ["gemini", "groq"]
    assert [provider.client for provider in manager.providers] == [gemini_client, groq_client]
