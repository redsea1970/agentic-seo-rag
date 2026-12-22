from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"

    llm_model: str = "qwen2.5:3b"
    embedding_model: str = "nomic-embed-text"

    google_collection: str = "google_seo"
    yandex_collection: str = "yandex_seo"

    chunk_size: int = 1200
    chunk_overlap: int = 150

    retrieval_top_k: int = 5
    max_agent_steps: int = 3

    @property
    def collections(self) -> dict[str, str]:
        return {
            "google": self.google_collection,
            "yandex": self.yandex_collection,
        }


settings = Settings()
