"""The guard: decide whether there are grounds to answer at all.

This runs *before* generation, which is the whole point. A model asked to answer
from a passage that does not contain the answer will usually answer anyway — not
because it is broken, but because answering is what it was trained to do. Telling
it "say you don't know" in the prompt helps and does not guarantee. The guard is
a decision made in code, on the retrieval evidence, before any model is involved.

Two signals have to agree:

1. **Coverage** — do the question's meaningful terms actually appear in the
   passage? Weighted by IDF, so a rare term ("per diem", "probation") counts far
   more than a common one ("company", "policy"). A question whose distinctive
   words are missing from the passage has not been answered by it.

2. **Retrieval score** — BM25 has to clear a floor. Coverage alone can be
   satisfied by a passage that repeats the question's words without containing
   the answer; the score catches the case where nothing in the corpus is close.

Either signal alone produces confident nonsense. Both together is the product.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Passage
from .retrieval import BM25, tokenize


@dataclass
class Grounds:
    answerable: bool
    coverage: float      # of the question's weight, how much the passage covers
    corpus_gap: float    # of the question's weight, how much the corpus never mentions
    score: float
    matched: list[str]
    missing: list[str]
    absent: list[str]    # terms that appear nowhere in the corpus at all
    passages: list[tuple[Passage, float]]

    @property
    def reason(self) -> str:
        if self.answerable:
            return "grounded"
        if not self.passages:
            return "nothing in the documents matched this question"
        if self.absent:
            return "these documents never mention: " + ", ".join(self.absent[:3])
        if self.score < 1.0:
            return "the closest passage is only weakly related"
        if self.missing:
            return "the closest passage does not cover: " + ", ".join(self.missing[:3])
        return "the match is too weak to answer from"


def assess(
    question: str,
    index: BM25,
    top_k: int,
    min_coverage: float,
    min_score: float,
    max_corpus_gap: float = 0.40,
) -> Grounds:
    hits = index.search(question, top_k=top_k)
    if not hits:
        terms = tokenize(question)
        return Grounds(False, 0.0, 1.0, 0.0, [], terms, terms, [])

    question_terms = list(dict.fromkeys(tokenize(question)))

    # Coverage is measured against the top passages only — not the union of
    # everything retrieved, and certainly not the whole corpus. An answer has to
    # live in one place. Widening the window here was the first version's bug: a
    # small corpus's combined vocabulary covers almost any question, so every
    # question looked grounded.
    visible = set()
    for passage, _ in hits[:2]:
        visible.update(tokenize(passage.indexable()))

    # A term that appears nowhere in the corpus is the single strongest signal
    # that the documents do not cover the question — "vacation", "insurance",
    # "CRM". Giving it an average weight buries that signal under the common
    # words around it, so an out-of-vocabulary term is weighted above the rarest
    # term the corpus contains, and can sink the question on its own.
    max_idf = max(index.idf.values())
    oov_weight = max_idf * 2.0

    weights = {
        term: (index.idf[term] if term in index.idf else oov_weight)
        for term in question_terms
    }
    total_weight = sum(weights.values()) or 1.0

    matched = [t for t in question_terms if t in visible]
    missing = [t for t in question_terms if t not in visible]
    coverage = sum(weights[t] for t in matched) / total_weight

    # Two failure modes, kept apart because they mean different things.
    #
    # A term missing from the *retrieved passage* might just mean the wrong
    # passage came back. A term missing from the *entire corpus* means these
    # documents do not discuss the subject at all — "vacation", "insurance",
    # "CRM" — and no amount of better retrieval will fix that. Averaging the two
    # into one score was the second version's bug: a question about health
    # insurance scored well because the corpus happens to mention insurance,
    # and the decisive word, "health", was diluted by the words around it.
    # A number in a question is the value being asked about, not the subject of
    # it. "Do I need approval to spend 500 EUR" is a question about approval
    # thresholds; 500 is absent from the corpus precisely because the answer is
    # that it falls between two documented limits. Counting it as missing topic
    # vocabulary refuses exactly the questions the documents answer best.
    absent = [
        t for t in question_terms
        if t not in index.idf and not t.isdigit()
    ]
    corpus_gap = sum(weights[t] for t in absent) / total_weight

    top_score = hits[0][1]
    answerable = (
        corpus_gap <= max_corpus_gap
        and coverage >= min_coverage
        and top_score >= min_score
    )

    return Grounds(
        answerable=answerable,
        coverage=round(coverage, 4),
        corpus_gap=round(corpus_gap, 4),
        score=round(top_score, 3),
        matched=matched,
        missing=missing,
        absent=absent,
        passages=hits,
    )
