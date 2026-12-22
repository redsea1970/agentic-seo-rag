from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from agentic_seo_rag.config import settings
from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.answer_generator import generate_answer
from agentic_seo_rag.query_rewriter import rewrite_query


KnowledgeBase = Literal["google", "yandex", "both"]


class AgentState(TypedDict):
    question: str
    knowledge_base: KnowledgeBase
    search_query: str
    method: str
    results: list[dict]
    evidence_sufficient: bool
    steps: int
    max_steps: int
    generate: bool
    answer: str
    sources: list[dict]


def route_query(question: str) -> KnowledgeBase:
    value = question.lower()

    google_terms = (
        "google", "гугл", "search console", "поисковая система google"
    )
    yandex_terms = (
        "yandex", "яндекс", "вебмастер", "метрика"
    )

    has_google = any(term in value for term in google_terms)
    has_yandex = any(term in value for term in yandex_terms)

    if has_google and has_yandex:
        return "both"
    if has_yandex:
        return "yandex"
    if has_google:
        return "google"

    return "both"


class AgenticSEORAG:
    def __init__(
        self,
        retrieval: Retrieval,
        max_steps: int = settings.max_agent_steps,
        answer_generator: Callable = generate_answer,
        query_rewriter: Callable = rewrite_query,
    ):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.retrieval = retrieval
        self.max_steps = max_steps
        self.answer_generator = answer_generator
        self.query_rewriter = query_rewriter

    def _build_graph(self):
        graph = StateGraph(AgentState)

        graph.add_node("retrieve", self._retrieve)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("generate", self._generate)

        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "evaluate")

        graph.add_conditional_edges(
            "evaluate",
            self._decide,
            {
                "accept": "generate",
                "rewrite": "rewrite",
            },
        )

        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("generate", END)

        return graph.compile()

    def run(
        self,
        question: str,
        method: str = "hybrid",
        knowledge_base: KnowledgeBase | None = None,
    ) -> dict:
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        if method not in {"bm25", "vector", "hybrid"}:
            raise ValueError("method must be bm25, vector, or hybrid")

        selected_base = knowledge_base or route_query(question)

        if selected_base not in {"google", "yandex", "both"}:
            raise ValueError(
                "knowledge_base must be google, yandex, or both"
            )

        initial_state: AgentState = {
            "question": question,
            "knowledge_base": selected_base,
            "search_query": question,
            "method": method,
            "results": [],
            "evidence_sufficient": False,
            "steps": 0,
            "max_steps": self.max_steps,
            "generate": True,
            "answer": "",
            "sources": [],
        }

        return self._build_graph().invoke(initial_state)

    def _retrieve(self, state: AgentState) -> dict:
        knowledge_bases = (
            ["google", "yandex"]
            if state["knowledge_base"] == "both"
            else [state["knowledge_base"]]
        )

        results = []

        for knowledge_base in knowledge_bases:
            results.extend(
                self.retrieval.search(
                    query=state["search_query"],
                    knowledge_base=knowledge_base,
                    method=state["method"],
                )
            )

        return {
            "results": results,
            "steps": state["steps"] + 1,
        }

    def _evaluate(self, state: AgentState) -> dict:
        results = state["results"]

        if state["method"] == "vector":
            sufficient = any(
                result.get("distance", 1) < 0.35
                for result in results
            )
        else:
            sufficient = any(
                result.get("score", 0) > 0
                for result in results
            )

        return {"evidence_sufficient": sufficient}

    def _rewrite(self, state: AgentState) -> dict:
        rewritten = self.query_rewriter(state["search_query"])

        if not rewritten or not rewritten.strip():
            rewritten = state["search_query"]

        return {"search_query": rewritten.strip()}

    def _generate(self, state: AgentState) -> dict:
        if not state.get("generate", False):
            return {}

        evidence = (
            state["results"]
            if state["evidence_sufficient"]
            else []
        )

        result = self.answer_generator(
            state["question"],
            evidence,
        )

        return {
            "answer": result["answer"],
            "sources": result["sources"],
        }

    @staticmethod
    def _decide(state: AgentState) -> str:
        if state["evidence_sufficient"]:
            return "accept"

        if state["steps"] >= state["max_steps"]:
            return "accept"

        return "rewrite"
