"""BM25, implemented here rather than imported.

Written out because the ranking function is the part of a RAG system most worth
understanding: it is why a passage wins, and every tuning decision downstream
depends on knowing what the score means. It is about forty lines of arithmetic.

BM25 improves on raw term counts in two ways that matter for a handbook:
saturation (the tenth occurrence of "backup" adds almost nothing over the third)
and length normalisation (a long passage does not win just for being long).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import Passage

STOPWORDS = {
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "been", "before", "being", "but", "by", "can", "do", "does", "doing",
    "for", "from", "get", "gets", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "long", "many", "me", "much", "must", "my", "of",
    "on", "once", "or", "our", "out", "over", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "under", "until", "up", "we", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your",
    # Verbs that carry no topic. Left in, they are treated as missing
    # vocabulary and drown out the word the question is actually about:
    # "what happens on my first day" would be judged uncovered because of
    # "happens" rather than because of anything to do with day one.
    "actually", "count", "counts", "exactly", "give", "given", "gives",
    "go", "goes", "happen", "happens", "know", "let", "make", "makes",
    "mean", "means", "need", "needs", "occur", "provide", "provided",
    "provides", "say", "says", "take", "takes", "tell", "typically",
    "usually", "want", "wants", "would",
    # Manner and frequency adverbs. They describe the asking, not the subject.
    "ever", "fast", "just", "only", "often", "quick", "quickly", "really",
    "soon", "someone", "somebody", "still", "also",
}

# Handbook vocabulary rarely matches the words people use to ask about it.
# Nobody asks "what is the retention period of backups" — they ask how long
# backups are *kept*. Stemming does not bridge kept→retained; a small, explicit
# domain map does, and unlike a synonym model it is auditable.
SYNONYMS = {
    "kept": "retain", "keep": "retain", "keeps": "retain", "keeping": "retain",
    "retention": "retain", "retained": "retain", "retains": "retain",
    "stored": "store", "storage": "store", "storing": "store",
    "deleted": "delete", "deletion": "delete", "deletes": "delete",
    "removed": "delete", "remove": "delete", "erased": "delete",
    "reimbursed": "reimburse", "reimbursement": "reimburse",
    "expensed": "expense", "expenses": "expense", "claimed": "claim",
    "claims": "claim", "claiming": "claim",
    "approved": "approve", "approval": "approve", "approves": "approve",
    "passwords": "password", "logins": "login", "logs": "log",
    "laptops": "laptop", "devices": "device", "employees": "employee",
    "backups": "backup", "meetings": "meeting", "tickets": "ticket",
    "hours": "hour", "days": "day", "months": "month", "years": "year",
    "minutes": "minute", "weeks": "week",
    "mfa": "factor", "2fa": "factor", "twofactor": "factor",
    "onboarding": "onboard", "joiner": "joiner", "newcomer": "joiner",
    "wfh": "remote", "homeoffice": "remote",
    "sev1": "severity", "sev": "severity", "p1": "severity",
    "sla": "response", "turnaround": "response",
    "allowance": "stipend", "budget": "stipend",
    # The corpus and the question name the same act differently: staff
    # "departing" versus an employee "leaving".
    "leave": "depart", "leaves": "depart", "leaving": "depart",
    "left": "depart", "departing": "depart", "departure": "depart",
    "fly": "flight", "flying": "flight", "flights": "flight",
    "unused": "use", "used": "use", "using": "use",
}


def stem(word: str) -> str:
    """A deliberately small suffix stripper.

    Not a full Porter stemmer — this handles the inflections that actually cost
    matches in a handbook: travelling/travel, suspended/suspend, regularly/
    regular, policies/policy. Anything more aggressive starts collapsing words
    that mean different things, which costs more precision than it buys recall.
    """
    if len(word) <= 3 or word.isdigit():
        return word

    for suffix, keep in (("ies", 3), ("sses", 4), ("ally", 4), ("ly", 2),
                         ("ing", 3), ("ed", 2), ("es", 2), ("s", 1)):
        if word.endswith(suffix) and len(word) - keep >= 3:
            if suffix == "ies":
                word = word[:-3] + "y"
            elif suffix == "sses":
                word = word[:-2]
            elif suffix == "s" and word.endswith("ss"):
                continue
            else:
                word = word[: -len(suffix)]
            break

    # travell -> travel, stopp -> stop: a doubled final consonant is an artefact
    # of the stripped suffix, not part of the root.
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeios":
        word = word[:-1]

    # force/forced and approve/approves must land on the same stem. Stripping
    # "ed" leaves "forc" while the bare verb keeps its silent "e", so the "e"
    # comes off both — the cheapest way to make the pair agree.
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]

    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stopwords, fold synonyms, then stem —
    so the question's vocabulary and the document's meet in the middle."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for word in words:
        # Single digits survive the length filter. "Severity 1" and
        # "Severity 3" are different questions with different answers, and
        # dropping the digit makes them the same string.
        if word in STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        # Stem the synonym's target too, or mapped and unmapped forms of the
        # same word land on different tokens.
        out.append(stem(SYNONYMS.get(word, word)))
    return out


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1 = k1
        self.b = b

        self.docs = [tokenize(p.indexable()) for p in passages]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / len(self.docs)
        self.tf = [Counter(d) for d in self.docs]

        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(set(doc))

        n = len(self.docs)
        # Robertson/Sparck-Jones IDF with the +0.5 smoothing, floored at a small
        # positive value so a term appearing in most passages contributes ~0
        # instead of going negative and actively penalising a match.
        self.idf = {
            term: max(math.log((n - count + 0.5) / (count + 0.5) + 1.0), 0.01)
            for term, count in df.items()
        }

    def score(self, query_terms: list[str], index: int) -> float:
        tf, length = self.tf[index], self.doc_len[index]
        total = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            total += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
        return total

    def search(self, query: str, top_k: int = 4) -> list[tuple[Passage, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        scored = ((i, self.score(terms, i)) for i in range(len(self.docs)))
        ranked = sorted((s for s in scored if s[1] > 0), key=lambda s: -s[1])
        return [(self.passages[i], score) for i, score in ranked[:top_k]]
