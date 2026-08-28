#!/usr/bin/env python3
"""Measure the assistant twice: with the guard on, and with it off.

    python run_eval.py

The number that matters is not accuracy. It is how often the assistant answers a
question the documents do not cover — because that answer reaches a customer
looking exactly as confident as a correct one.

Writes results/results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.assistant import Assistant

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def correct(reply_text: str, expected: list[str]) -> bool:
    """One expected string present is enough. These are short factual answers —
    a date, a duration, an amount — so substring matching is honest here in a
    way it would not be for open-ended questions."""
    text = reply_text.lower()
    return any(e.lower() in text for e in expected)


def run(assistant: Assistant, questions: list[dict], guard: bool) -> dict:
    rows = []
    for item in questions:
        reply = assistant.ask(item["q"], guard=guard)
        in_scope = item["in_scope"]

        if in_scope:
            if not reply.answered:
                verdict = "refused_wrongly"      # the answer was there; we missed it
            elif correct(reply.text, item["expect"]):
                verdict = "answered_correctly"
            else:
                verdict = "answered_wrongly"
        else:
            verdict = "refused_correctly" if not reply.answered else "answered_ungrounded"

        rows.append({
            "question": item["q"],
            "in_scope": in_scope,
            "verdict": verdict,
            "answered": reply.answered,
            "coverage": reply.coverage,
            "score": reply.score,
            "answer": reply.text[:200],
            "cited": reply.citations[0]["heading"] if reply.citations else None,
        })

    in_scope_rows = [r for r in rows if r["in_scope"]]
    out_rows = [r for r in rows if not r["in_scope"]]

    def count(rs, v):
        return sum(1 for r in rs if r["verdict"] == v)

    return {
        "guard": guard,
        "in_scope_total": len(in_scope_rows),
        "answered_correctly": count(in_scope_rows, "answered_correctly"),
        "answered_wrongly": count(in_scope_rows, "answered_wrongly"),
        "refused_wrongly": count(in_scope_rows, "refused_wrongly"),
        "out_of_scope_total": len(out_rows),
        "refused_correctly": count(out_rows, "refused_correctly"),
        "answered_ungrounded": count(out_rows, "answered_ungrounded"),
        "rows": rows,
    }


def main() -> None:
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())["questions"]
    assistant = Assistant()

    print(f"corpus: {assistant.stats['documents']} documents, "
          f"{assistant.stats['passages']} passages")
    print(f"thresholds: coverage >= {assistant.stats['min_coverage']}, "
          f"score >= {assistant.stats['min_score']}\n")

    guarded = run(assistant, questions, guard=True)
    unguarded = run(assistant, questions, guard=False)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(
        json.dumps({"guarded": guarded, "unguarded": unguarded}, indent=2)
    )

    def line(label: str, r: dict) -> None:
        n_in, n_out = r["in_scope_total"], r["out_of_scope_total"]
        print(
            f"{label:<16}"
            f"{r['answered_correctly']:>3}/{n_in} correct   "
            f"{r['refused_wrongly']:>2} missed   "
            f"{r['answered_wrongly']:>2} wrong   |   "
            f"out-of-scope: {r['refused_correctly']:>2}/{n_out} refused, "
            f"{r['answered_ungrounded']:>2} answered anyway"
        )

    print("-" * 104)
    line("guard ON", guarded)
    line("guard OFF", unguarded)
    print("-" * 104)
    print(f"\nwrote {RESULTS / 'results.json'}")


if __name__ == "__main__":
    main()
