"""Tunable behaviour, in one place.

The two thresholds below are the entire product decision: they set where the
assistant stops answering and starts saying "that isn't in these documents."
Both are deliberately visible and adjustable, because the right place to draw
that line depends on what a wrong answer costs the business.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    CORPUS_DIR: Path = BASE_DIR / "data" / "handbook"

    # --- Chunking ---
    # Passages are built per markdown section, then split if a section is long.
    # Short passages retrieve precisely but lose context; long ones retrieve
    # loosely and bury the answer. ~110 words is a paragraph-sized middle.
    CHUNK_WORDS: int = 110
    CHUNK_OVERLAP_WORDS: int = 25

    # --- Retrieval ---
    TOP_K: int = 4
    BM25_K1: float = 1.5
    BM25_B: float = 0.75

    # --- The grounding guard ---
    # A question is answerable only if the retrieved passage actually covers the
    # question's meaningful terms. Coverage is IDF-weighted, so a rare term like
    # "per diem" counts for far more than "how" or "company".
    MIN_COVERAGE: float = 0.38
    # A question whose vocabulary is largely absent from the corpus is not a
    # retrieval failure — it is a question about something these documents do
    # not discuss.
    MAX_CORPUS_GAP: float = 0.40
    # Coverage alone can be fooled by a passage that repeats the words without
    # containing the answer, so the retrieval score has to clear a floor too.
    MIN_SCORE: float = 2.0

    # --- Generation ---
    # With no API key the assistant answers extractively, straight from the
    # passage. The guard is identical either way — it runs before generation,
    # so the refusal behaviour does not depend on which model is behind it.
    LLM_PROVIDER: str = "auto"       # auto | openai | anthropic | google | extractive
    OPENAI_MODEL: str = "gpt-4o-mini"
    ANTHROPIC_MODEL: str = "claude-3-5-haiku-20241022"
    GOOGLE_MODEL: str = "gemini-1.5-flash"

    HOST: str = "0.0.0.0"
    PORT: int = 8000


settings = Settings()
