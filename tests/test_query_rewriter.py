from types import SimpleNamespace

import pytest

from agentic_seo_rag import query_rewriter


def test_rewrite_query_returns_rewritten_text(monkeypatch):
    def fake_chat(**kwargs):
        return SimpleNamespace(
            message=SimpleNamespace(
                content="Google Search Console индексация страниц"
            )
        )

    monkeypatch.setattr(query_rewriter.ollama, "chat", fake_chat)

    result = query_rewriter.rewrite_query(
        "Почему Google не индексирует сайт?"
    )

    assert result == "Google Search Console индексация страниц"


def test_rewrite_query_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        query_rewriter.rewrite_query(" ")


def test_rewrite_query_falls_back_on_empty_model_response(monkeypatch):
    monkeypatch.setattr(
        query_rewriter.ollama,
        "chat",
        lambda **kwargs: SimpleNamespace(
            message=SimpleNamespace(content="  ")
        ),
    )

    result = query_rewriter.rewrite_query("Google indexing")

    assert result == "Google indexing"


def test_rewrite_query_passes_model_to_ollama(monkeypatch):
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content="Yandex indexing")
        )

    monkeypatch.setattr(query_rewriter.ollama, "chat", fake_chat)

    query_rewriter.rewrite_query("Индексация Яндекс", model="test-model")

    assert captured["model"] == "test-model"
    assert captured["stream"] is False
    assert captured["messages"][1]["content"] == "Индексация Яндекс"
