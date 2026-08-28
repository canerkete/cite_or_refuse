"""Produce the answer, once the guard has allowed one.

Two generators, same contract. Extractive is the default so the project runs
with no API key and no cost: it selects the sentences from the retrieved passage
that best cover the question. If a key is present, an LLM writes the answer
instead — from the same passages, under instructions to use nothing else.

The guard does not change between the two. That separation is deliberate: the
refusal behaviour is a property of the system, not of whichever model happens to
be behind it this month.
"""

from __future__ import annotations

import os
import re

from .config import Settings
from .grounding import Grounds
from .retrieval import tokenize

# The specific reason is carried separately, so the UI can show it once rather
# than repeating it inside the sentence.
REFUSAL = (
    "I can't answer that from these documents. Rather than guess, here is what "
    "I'd need: either a document that covers it, or someone who does."
)

SYSTEM_PROMPT = """You answer questions using ONLY the passages provided.

Rules:
- If the passages contain the answer, give it in two or three sentences, plainly.
- Use no outside knowledge, even if you are confident it is correct.
- Do not soften, hedge, or pad. No "based on the provided context" preamble.
- If the passages do not contain the answer, reply with exactly: INSUFFICIENT
"""


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 15]


QUANTITY_QUESTION = re.compile(
    r"\bhow (?:long|much|many|often|quickly|soon)\b|"
    r"\b(?:target|limit|threshold|period|deadline|stipend|per diem|rate)\b",
    re.IGNORECASE,
)

# A number with a unit attached is what a "how long / how much" question is
# actually asking for. A bare number is not: "Severity 1" and "16 characters"
# look alike to a matcher and only one of them is an answer.
QUANTITY_VALUE = re.compile(
    r"\d+\s*(?:minute|hour|day|week|month|year|eur|usd|character|%|percent)",
    re.IGNORECASE,
)

# Sentences that talk *about* the answer rather than giving it. They repeat the
# question's vocabulary densely, which is exactly why they beat the real answer
# on term matching alone.
META_OPENER = re.compile(
    r"^(?:these|those|this|that|it|they)\s+(?:are|is|was|were)\b", re.IGNORECASE
)


def extractive_answer(question: str, grounds: Grounds, idf: dict[str, float]) -> str:
    """Pick the sentence that answers, not the one that discusses the answer.

    Term overlap alone reliably picks the wrong sentence in a reference
    document, because the sentence explaining what a target *means* repeats
    "response" and "target" more than the line that states one. Three
    corrections, in order of how much they matter:

    1. Stay inside one document. An answer assembled from two sources reads as
       authoritative and is wrong twice as often.
    2. If the question asks for a quantity, prefer a sentence that contains one.
    3. Discount sentences that open by referring back to something else.
    """
    question_terms = set(tokenize(question))
    wants_quantity = bool(QUANTITY_QUESTION.search(question))

    # Only the top passage, plus a runner-up from the same document if it is
    # genuinely close — never a passage from somewhere else.
    top_passage, top_score = grounds.passages[0]
    considered = [top_passage]
    for passage, score in grounds.passages[1:]:
        if passage.source_file == top_passage.source_file and score > top_score * 0.75:
            considered.append(passage)
            break

    scored: list[tuple[float, str]] = []
    for passage in considered:
        for sentence in split_sentences(passage.text):
            terms = set(tokenize(sentence))
            hit = question_terms & terms
            if not hit:
                continue

            weight = sum(idf.get(t, 0.5) for t in hit)
            if wants_quantity and QUANTITY_VALUE.search(sentence):
                weight *= 2.2
            if META_OPENER.match(sentence.strip()):
                weight *= 0.35
            # Brevity: the answer to a factual question is usually the short
            # sentence, not the paragraph of context around it.
            weight /= 1 + len(terms) / 18

            scored.append((weight, sentence))

    if not scored:
        return top_passage.text[:320]

    scored.sort(key=lambda s: -s[0])
    best = [scored[0][1]]
    if len(scored) > 1 and scored[1][0] > scored[0][0] * 0.7:
        best.append(scored[1][1])
    return " ".join(best)


def _llm_provider(settings: Settings) -> tuple[str, str] | None:
    """Resolve provider from the configured preference and the keys present.

    A missing key falls back to extractive answering, never to a different
    vendor: silently serving a request for one model from another would make
    every claim about behaviour untraceable.
    """
    keys = {
        "openai": os.getenv("OPENAI_API_KEY", "").strip(),
        "anthropic": os.getenv("ANTHROPIC_API_KEY", "").strip(),
        "google": os.getenv("GOOGLE_API_KEY", "").strip(),
    }
    models = {
        "openai": settings.OPENAI_MODEL,
        "anthropic": settings.ANTHROPIC_MODEL,
        "google": settings.GOOGLE_MODEL,
    }

    choice = settings.LLM_PROVIDER
    if choice == "extractive":
        return None
    if choice in keys:
        return (choice, models[choice]) if keys[choice] else None
    for provider in ("anthropic", "openai", "google"):
        if keys[provider]:
            return provider, models[provider]
    return None


def llm_answer(question: str, grounds: Grounds, settings: Settings) -> str | None:
    resolved = _llm_provider(settings)
    if resolved is None:
        return None
    provider, model = resolved

    context = "\n\n".join(
        f"[{i + 1}] {p.citation}\n{p.text}"
        for i, (p, _) in enumerate(grounds.passages)
    )
    user = f"Passages:\n\n{context}\n\nQuestion: {question}"

    try:
        if provider == "anthropic":
            from anthropic import Anthropic

            response = Anthropic().messages.create(
                model=model, max_tokens=400, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}],
            )
            text = response.content[0].text.strip()

        elif provider == "openai":
            from openai import OpenAI

            response = OpenAI().chat.completions.create(
                model=model, max_tokens=400,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            )
            text = response.choices[0].message.content.strip()

        else:  # google
            import google.generativeai as genai

            genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
            response = genai.GenerativeModel(
                model, system_instruction=SYSTEM_PROMPT
            ).generate_content(user)
            text = response.text.strip()

    except Exception:  # noqa: BLE001 - a provider outage must not break the app
        return None

    # The model is allowed a second opinion on grounding, but only in the
    # direction of refusing. It can decline a question the guard let through;
    # it cannot answer one the guard blocked, because it never sees those.
    return None if text.upper().startswith("INSUFFICIENT") else text
