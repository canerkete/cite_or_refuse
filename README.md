# Cite or Refuse

**A document chatbot that answers with a citation, or tells you the answer isn't
in your documents.** It doesn't guess, and there are numbers to show it doesn't.

Point it at a folder of your documents, ask questions, get answers with the
source passage attached. Ask something the documents don't cover and it says so
instead of inventing an answer that sounds right.

---

## The problem

Every company that puts a chatbot on its documents runs into the same thing: the
bot answers everything. Ask it about a policy that doesn't exist and it will
assemble a confident, plausible, wrong answer out of whatever text was nearest.

That's not a bug in the model. Answering is what a language model does. Telling
it "say you don't know" in the prompt helps and doesn't guarantee — and the
wrong answer arrives looking exactly as confident as a right one, which is what
makes it expensive. Somebody acts on it.

**So the decision to answer is made in code, before the model is involved.**

![Answering with a citation, and refusing what isn't covered](docs/screenshots/chat-guard-on-light.png)

Two questions, same assistant. The first is in the handbook, so it answers and
shows the passage it came from. The second isn't, so it refuses — and still
shows the closest passage it found, labelled *not close enough*, because "here's
what I looked at and why it doesn't answer you" is more useful than a flat no.

---

## What happens without the guard

The same assistant, same documents, guard switched off:

![The same questions answered anyway, from unrelated passages](docs/screenshots/chat-guard-off.png)

*What is the parental leave policy?* → an answer about **alcohol and expense
reimbursement**.
*How many vacation days do I get?* → an answer about the **meal per diem**.

Both are marked "answered from the documents". Both cite a real source. Both are
completely wrong — and nothing on screen distinguishes them from the correct
answer above. That is the failure mode this project exists to remove.

---

## Measured

42 labelled questions — 30 the handbook answers, 12 it doesn't — run through the
system twice, once with the guard and once without. `python run_eval.py`
reproduces this exactly.

| | Answered correctly | Wrongly refused | **Out-of-scope refused** | **Made up an answer** |
|---|---:|---:|---:|---:|
| **Guard on** | 29 / 30 | **0** | **12 / 12** | **0** |
| Guard off | 29 / 30 | 0 | 1 / 12 | **11** |

**The guard costs nothing and prevents everything.** It doesn't refuse a single
question the documents actually answer — the in-scope score is identical either
way — and it stops all 12 questions the documents don't cover, where the
unguarded version confidently answers 11 of them.

The one in-scope miss is honest: asked *"What happens on my first day?"* it
returns *"We deliberately do not assign work on the first day"* instead of
*"Day 1 is setup and introductions only."* Both are true statements about day
one; the grader wanted the second. Loosening the grader would make the number
prettier and mean less.

---

## How the guard works

Two signals have to agree before the assistant is allowed to answer.

**1. Does the corpus discuss this at all?** Every question term is checked
against the whole corpus vocabulary. A word that appears *nowhere* — "vacation",
"parental", "CRM" — is the strongest possible evidence that these documents
don't cover the subject, and no amount of better retrieval will change that. It
is weighted above the rarest word the corpus does contain, so it can sink a
question on its own.

**2. Does the retrieved passage cover the question?** IDF-weighted, so "per
diem" counts for far more than "company" or "policy", and measured against the
top passages only — not against the whole corpus. An answer has to live in one
place.

Plus a floor on the BM25 score, because coverage alone can be satisfied by a
passage that repeats the question's words without containing the answer.

### What it took to get there

The first version approved almost everything: coverage was measured against the
union of all retrieved passages, and in a small corpus that union covers any
question you can ask. The second version separated the two failure modes above,
which fixed out-of-scope but started refusing real questions — a number in the
question ("approval to spend **500** EUR") was being read as missing vocabulary,
when 500 is absent precisely *because* the answer is that it falls between two
documented limits. Numbers are now excluded from that signal.

Then a third: single digits were being dropped by the tokenizer's minimum length
filter, so "Severity 1" and "Severity 3" were the same string and the assistant
could not tell two different SLAs apart.

Each of those was found by the eval, not by reading the code.

---

## Run it

```bash
git clone https://github.com/canerkete/cite-or-refuse.git
cd cite-or-refuse
pip install -r requirements.txt
uvicorn app:app --reload      # http://localhost:8000
```

Or with Docker:

```bash
docker compose up --build
```

**No API key needed.** By default the assistant answers extractively — it
selects the sentence from the retrieved passage that answers the question. Set
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GOOGLE_API_KEY` and a model writes the
answer instead, from the same passages, under instructions to use nothing else.

The guard is identical either way. It runs before generation, so the refusal
behaviour is a property of the system rather than of whichever model is behind
it this month. A missing key falls back to extractive answering and never to a
different vendor.

### Use your own documents

Drop markdown files into `data/handbook/` and restart. Chunking follows the
document's own headings, and each passage carries its heading into the index —
"## Backups" tells the retriever more about a paragraph than most of its
sentences do.

---

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Chat interface |
| `POST` | `/api/ask` | `{question, guard}` → answer, citations, coverage, score |
| `GET` | `/api/stats` | Corpus size and the active thresholds |

Every response carries the numbers the decision was made on, so a refusal can be
audited rather than argued with.

---

## Layout

```
app.py                  FastAPI: chat UI and the ask endpoint
static/chat.html        the interface
src/
  corpus.py             markdown → passages, chunked on the document's headings
  retrieval.py          BM25 written out, with stemming and a domain synonym map
  grounding.py          the guard — coverage, corpus gap, score
  answer.py             extractive answering, optional LLM, the refusal
  assistant.py          retrieve → assess → answer or refuse
data/handbook/          the corpus (a fictional company's internal handbook)
eval/questions.json     42 labelled questions, in-scope and out-of-scope
run_eval.py             the measurement above
```

Python 3.11 · FastAPI · Docker · no vector database, no embedding API

---

## Built by

**Caner Kete** — I build automation and AI systems that run in production, and I
measure what they cost and how often they're right rather than assuming.

📧 ckete57@gmail.com · 🐙 [github.com/canerkete](https://github.com/canerkete)

## License

MIT — see [LICENSE](LICENSE). Use it, fork it, point it at your own documents.
