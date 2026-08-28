"""Turn a folder of markdown into retrievable passages.

Chunking is done per markdown section rather than by a blind character window,
and every chunk keeps its document title and heading. That heading is often the
most informative words in the passage — "## Backups" tells you more about what a
paragraph is for than most of its sentences do — and carrying it into the index
is the cheapest retrieval improvement available.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document: str      # human-readable document title
    heading: str       # the section this came from
    text: str
    source_file: str

    @property
    def citation(self) -> str:
        return f"{self.document} › {self.heading}"

    def indexable(self) -> str:
        """What the retriever sees: heading words included, weighted by repetition
        rather than by a separate field score — simpler, and good enough here."""
        return f"{self.heading}. {self.heading}. {self.text}"


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]

    step = max(size - overlap, 1)
    windows = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        if len(window) < 25 and windows:
            # A trailing scrap belongs to the previous window, not on its own.
            windows[-1] = windows[-1] + " " + " ".join(window)
            break
        windows.append(" ".join(window))
        if start + size >= len(words):
            break
    return windows


def load_passages(corpus_dir: Path, chunk_words: int, overlap: int) -> list[Passage]:
    passages: list[Passage] = []

    for path in sorted(Path(corpus_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")

        title_match = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
        document = title_match.group(1).strip() if title_match else path.stem

        # Split on level-2 headings; anything before the first one is intro text.
        parts = re.split(r"^##\s+(.+)$", raw, flags=re.MULTILINE)
        sections: list[tuple[str, str]] = []
        if parts[0].strip():
            body = re.sub(r"^#\s+.+$", "", parts[0], flags=re.MULTILINE).strip()
            if body:
                sections.append(("Overview", body))
        for i in range(1, len(parts), 2):
            sections.append((parts[i].strip(), parts[i + 1].strip()))

        for heading, body in sections:
            for n, chunk in enumerate(_split_words(body, chunk_words, overlap)):
                if not chunk.strip():
                    continue
                passages.append(
                    Passage(
                        passage_id=f"{path.stem}#{len(passages):03d}",
                        document=document,
                        heading=heading,
                        text=chunk.strip(),
                        source_file=path.name,
                    )
                )

    if not passages:
        raise ValueError(f"no markdown documents found in {corpus_dir}")
    return passages
