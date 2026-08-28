"""HTTP entrypoint: the chat UI and the ask endpoint.

The `guard` flag comes in from the client on every request so the difference can
be demonstrated live, side by side, on the same question. In a real deployment
you would fix it on in configuration and not expose the switch at all.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.assistant import Assistant
from src.config import BASE_DIR, settings

SUGGESTIONS = [
    {"q": "How long are database backups kept?", "kind": "covered"},
    {"q": "What is the first response target for a severity 1 ticket?", "kind": "covered"},
    {"q": "How much is the home office stipend?", "kind": "covered"},
    {"q": "Do I need approval to spend 500 EUR?", "kind": "covered"},
    {"q": "What is the parental leave policy?", "kind": "not covered"},
    {"q": "How many vacation days do I get per year?", "kind": "not covered"},
    {"q": "What health insurance does the company provide?", "kind": "not covered"},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant(settings)
    yield


app = FastAPI(
    title="Cite or Refuse",
    description="A document assistant that answers with a citation, or says the documents don't cover it.",
    version="1.0.0",
    lifespan=lifespan,
)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    guard: bool = True


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(BASE_DIR / "static" / "chat.html")


@app.get("/api/stats")
async def stats():
    return {**app.state.assistant.stats, "suggestions": SUGGESTIONS}


@app.post("/api/ask")
async def ask(payload: Question):
    reply = app.state.assistant.ask(payload.question.strip(), guard=payload.guard)
    return reply.to_dict()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=settings.HOST, port=settings.PORT)
