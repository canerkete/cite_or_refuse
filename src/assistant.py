"""Ties retrieval, the guard and generation into one call.

    retrieve → assess grounds → answer or refuse

The `guard` flag exists for the demo and for the evaluation: turning it off
keeps everything else identical and lets the assistant answer regardless of
whether the evidence supports it. That is the comparison the whole project is
built to make visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .answer import REFUSAL, extractive_answer, llm_answer
from .config import Settings, settings as default_settings
from .corpus import load_passages
from .grounding import assess
from .retrieval import BM25


@dataclass
class Reply:
    answered: bool
    text: str
    coverage: float
    score: float
    reason: str
    generator: str
    guard: bool
    citations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answered": self.answered,
            "text": self.text,
            "coverage": self.coverage,
            "score": self.score,
            "reason": self.reason,
            "generator": self.generator,
            "guard": self.guard,
            "citations": self.citations,
        }


class Assistant:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or default_settings
        self.passages = load_passages(
            self.settings.CORPUS_DIR,
            self.settings.CHUNK_WORDS,
            self.settings.CHUNK_OVERLAP_WORDS,
        )
        self.index = BM25(self.passages, self.settings.BM25_K1, self.settings.BM25_B)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "documents": len({p.source_file for p in self.passages}),
            "passages": len(self.passages),
            "min_coverage": self.settings.MIN_COVERAGE,
            "min_score": self.settings.MIN_SCORE,
        }

    def ask(self, question: str, guard: bool = True) -> Reply:
        grounds = assess(
            question,
            self.index,
            self.settings.TOP_K,
            self.settings.MIN_COVERAGE,
            self.settings.MIN_SCORE,
            self.settings.MAX_CORPUS_GAP,
        )

        citations = [
            {
                "document": p.document,
                "heading": p.heading,
                "text": p.text,
                "score": round(score, 2),
                "source_file": p.source_file,
            }
            for p, score in grounds.passages
        ]

        if not grounds.answerable and guard:
            return Reply(
                answered=False,
                text=REFUSAL,
                coverage=grounds.coverage,
                score=grounds.score,
                reason=grounds.reason,
                generator="refused",
                guard=True,
                # The passages are still returned on a refusal. "Here is the
                # closest thing I found, and it isn't close enough" is more
                # useful to the reader than a bare no.
                citations=citations,
            )

        if not grounds.passages:
            return Reply(
                False, REFUSAL,
                0.0, 0.0, "no match", "refused", guard, [],
            )

        text = llm_answer(question, grounds, self.settings)
        generator = self.settings.LLM_PROVIDER if text else "extractive"
        if text is None:
            text = extractive_answer(question, grounds, self.index.idf)

        return Reply(
            answered=True,
            text=text,
            coverage=grounds.coverage,
            score=grounds.score,
            reason="grounded" if grounds.answerable else "guard disabled",
            generator=generator,
            guard=guard,
            citations=citations,
        )
