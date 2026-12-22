from types import SimpleNamespace

import pytest

from agentic_seo_rag import answer_generator


def test_generate_answer_returns_abstention_without_results():
    result = answer_generator.generate_answer("Что такое SEO?", [])

    assert result == {
        "answer": answer_generator.ABSTENTION,
        "sources": [],
    }


def test_generate_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        answer_generator.generate_answer(" ", [])


def test_generate_answer_uses_evidence_and_returns_sources(monkeypatch):
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(
                content="Google использует индексирование страниц [Источник 1]."
            )
        )

    monkeypatch.setattr(answer_generator.ollama, "chat", fake_chat)

    results = [
        {
            "id": "google:0",
            "source": "google_seo_guide.md",
            "knowledge_base": "google",
            "text": "Google индексирует страницы сайта.",
        },
        {
            "id": "google:1",
            "source": "google_seo_guide.md",
            "knowledge_base": "google",
            "text": "Проверяйте индексирование через Search Console.",
        },
    ]

    result = answer_generator.generate_answer(
        "Как Google индексирует страницы?",
        results,
    )

    assert result["answer"].startswith("Google использует")
    assert len(result["sources"]) == 2
    assert result["sources"][0]["knowledge_base"] == "google"

    messages = captured["messages"]
    assert "Google индексирует страницы сайта." in messages[1]["content"]
    assert "google:0" in messages[1]["content"]
    assert "Не смешивай рекомендации Google и Яндекса." in messages[0]["content"]


def test_generate_answer_deduplicates_sources(monkeypatch):
    monkeypatch.setattr(
        answer_generator.ollama,
        "chat",
        lambda **kwargs: SimpleNamespace(
            message=SimpleNamespace(content="Ответ [Источник 1].")
        ),
    )

    result = answer_generator.generate_answer(
        "Вопрос",
        [
            {
                "id": "google:0",
                "source": "google_seo_guide.md",
                "knowledge_base": "google",
                "text": "Фрагмент 1",
            },
            {
                "id": "google:0",
                "source": "google_seo_guide.md",
                "knowledge_base": "google",
                "text": "Фрагмент 2",
            },
        ],
    )

    assert len(result["sources"]) == 1


def test_generate_answer_uses_abstention_for_empty_model_response(monkeypatch):
    monkeypatch.setattr(
        answer_generator.ollama,
        "chat",
        lambda **kwargs: SimpleNamespace(
            message=SimpleNamespace(content="  ")
        ),
    )

    result = answer_generator.generate_answer(
        "Вопрос",
        [
            {
                "id": "google:0",
                "source": "google_seo_guide.md",
                "knowledge_base": "google",
                "text": "Фрагмент",
            }
        ],
    )

    assert result["answer"] == answer_generator.ABSTENTION
    assert len(result["sources"]) == 1
