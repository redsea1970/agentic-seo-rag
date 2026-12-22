import pytest

from agentic_seo_rag.agent import AgenticSEORAG, route_query


class FakeRetrieval:
    def __init__(self, results=None):
        self.results = results or []
        self.calls = []

    def search(self, query, knowledge_base, method):
        self.calls.append((query, knowledge_base, method))
        return [
            dict(item)
            for item in self.results
            if item["knowledge_base"] == knowledge_base
        ]


def test_route_query_google():
    assert route_query("Как работает Google Search Console?") == "google"


def test_route_query_yandex():
    assert route_query("Как работает Яндекс Вебмастер?") == "yandex"


def test_route_query_both():
    assert route_query("Сравнить Google и Яндекс") == "both"


def test_route_query_general_question_defaults_to_both():
    assert route_query("Как улучшить индексацию сайта?") == "both"


def test_agent_rejects_non_positive_max_steps():
    with pytest.raises(ValueError, match="max_steps"):
        AgenticSEORAG(FakeRetrieval(), max_steps=0)


def test_graph_retrieves_from_both_knowledge_bases():
    retrieval = FakeRetrieval()
    agent = AgenticSEORAG(retrieval)

    initial_state = {
        "question": "Сравнить Google и Яндекс",
        "knowledge_base": "both",
        "search_query": "Сравнить Google и Яндекс",
        "method": "bm25",
        "results": [],
        "evidence_sufficient": False,
        "steps": 0,
        "max_steps": 3,
        "answer": "",
        "sources": [],
    }

    agent._build_graph().invoke(initial_state)

    assert {call[1] for call in retrieval.calls} == {"google", "yandex"}


def test_graph_stops_after_max_steps():
    retrieval = FakeRetrieval()
    agent = AgenticSEORAG(
        retrieval,
        max_steps=3,
        query_rewriter=lambda query: query + " SEO",
    )

    initial_state = {
        "question": "SEO indexing",
        "knowledge_base": "google",
        "search_query": "SEO indexing",
        "method": "bm25",
        "results": [],
        "evidence_sufficient": False,
        "steps": 0,
        "max_steps": 3,
        "answer": "",
        "sources": [],
    }

    result = agent._build_graph().invoke(initial_state)

    assert result["steps"] == 3
    assert len(retrieval.calls) == 3


def test_graph_stops_early_when_evidence_is_sufficient():
    retrieval = FakeRetrieval([
        {
            "id": "g1",
            "text": "Google indexing",
            "source": "google_seo_guide.md",
            "knowledge_base": "google",
            "score": 1.0,
        }
    ])
    agent = AgenticSEORAG(retrieval, max_steps=3)

    initial_state = {
        "question": "Google indexing",
        "knowledge_base": "google",
        "search_query": "Google indexing",
        "method": "bm25",
        "results": [],
        "evidence_sufficient": False,
        "steps": 0,
        "max_steps": 3,
        "answer": "",
        "sources": [],
    }

    result = agent._build_graph().invoke(initial_state)

    assert result["steps"] == 1
    assert len(retrieval.calls) == 1
    assert result["evidence_sufficient"] is True


def test_rewrite_changes_search_query():
    agent = AgenticSEORAG(
        FakeRetrieval(),
        query_rewriter=lambda query: "Google Search Console indexing",
    )

    state = {
        "question": "Google SEO indexing",
        "knowledge_base": "google",
        "search_query": "Google SEO indexing",
        "method": "bm25",
        "results": [],
        "evidence_sufficient": False,
        "steps": 1,
        "max_steps": 3,
        "answer": "",
        "sources": [],
    }

    result = agent._rewrite(state)

    assert result["search_query"] != state["search_query"]

def test_run_searches_only_google_and_generates_answer():
    retrieval = FakeRetrieval([
        {
            "id": "google:0",
            "text": "Google SEO",
            "source": "google_seo_guide.md",
            "knowledge_base": "google",
            "score": 1.0,
        }
    ])
    generated = {}

    def fake_generator(question, evidence):
        generated["question"] = question
        generated["evidence"] = evidence
        return {"answer": "Google answer", "sources": []}

    agent = AgenticSEORAG(
        retrieval,
        answer_generator=fake_generator,
    )

    result = agent.run("Как работает Google SEO?", method="bm25")

    assert result["answer"] == "Google answer"
    assert {call[1] for call in retrieval.calls} == {"google"}
    assert len(generated["evidence"]) == 1


def test_run_searches_only_yandex():
    retrieval = FakeRetrieval()
    agent = AgenticSEORAG(
        retrieval,
        query_rewriter=lambda query: query + " SEO",
        answer_generator=lambda question, evidence: {
            "answer": "No evidence",
            "sources": [],
        },
    )

    agent.run("Как работает Яндекс Вебмастер?", method="bm25")

    assert {call[1] for call in retrieval.calls} == {"yandex"}


def test_run_searches_both_collections():
    retrieval = FakeRetrieval()
    agent = AgenticSEORAG(
        retrieval,
        query_rewriter=lambda query: query + " SEO",
        answer_generator=lambda question, evidence: {
            "answer": "No evidence",
            "sources": [],
        },
    )

    agent.run("Как сравнить Google и Яндекс?", method="bm25")

    assert {call[1] for call in retrieval.calls} == {"google", "yandex"}


def test_run_passes_empty_evidence_when_results_are_insufficient():
    retrieval = FakeRetrieval()
    generated = []

    def fake_generator(question, evidence):
        generated.append(evidence)
        return {"answer": "Insufficient", "sources": []}

    agent = AgenticSEORAG(
        retrieval,
        max_steps=2,
        query_rewriter=lambda query: query + " SEO",
        answer_generator=fake_generator,
    )

    result = agent.run("Google SEO", method="bm25")

    assert result["steps"] == 2
    assert generated == [[]]
    assert result["answer"] == "Insufficient"


def test_run_rejects_invalid_method():
    agent = AgenticSEORAG(FakeRetrieval())

    with pytest.raises(ValueError, match="method"):
        agent.run("Google SEO", method="invalid")


def test_run_rejects_invalid_knowledge_base():
    agent = AgenticSEORAG(FakeRetrieval())

    with pytest.raises(ValueError, match="knowledge_base"):
        agent.run("Google SEO", knowledge_base="invalid")


def test_run_rejects_empty_question():
    agent = AgenticSEORAG(FakeRetrieval())

    with pytest.raises(ValueError, match="question"):
        agent.run(" ")
