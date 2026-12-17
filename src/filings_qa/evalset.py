"""Load and validate the hand-checked question set in eval/questions.jsonl.

Every answerable question carries one or more evidence quotes copied from the
filing. `validate` checks each quote really appears in the parsed text of that
filing, so a typo or a parser change that drops the passage is caught before
it silently turns a correct system answer into a "wrong" one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from filings_qa.chunk import document_text
from filings_qa.parse import parse_filing

QUESTION_TYPES = {"numeric", "qualitative", "unanswerable"}


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    type: str
    ticker: str
    accession: str | None
    answer: str
    evidence: list[str] = field(default_factory=list)
    section: str | None = None
    verified: bool = False  # flipped to true once a person has checked the answer


def load_questions(path: Path) -> list[Question]:
    questions = []
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(Question(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: {exc}") from None
    return questions


def _normalize(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def validate(questions: list[Question], raw_dir: Path) -> list[str]:
    """Return a list of problems; empty means the set is consistent."""
    problems = []
    seen: set[str] = set()
    texts: dict[str, str] = {}

    for q in questions:
        where = f"{q.id}"
        if q.id in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(q.id)
        if q.type not in QUESTION_TYPES:
            problems.append(f"{where}: unknown type {q.type!r}")
            continue
        if q.type == "unanswerable":
            if q.evidence:
                problems.append(f"{where}: unanswerable question should have no evidence")
            continue
        if not q.accession or not q.evidence:
            problems.append(f"{where}: answerable question needs accession and evidence")
            continue

        if q.accession not in texts:
            matches = list(Path(raw_dir).glob(f"{q.ticker}/*_{q.accession}.htm"))
            if not matches:
                problems.append(f"{where}: filing {q.ticker} {q.accession} not in {raw_dir}")
                continue
            form = json.loads(matches[0].with_suffix(".json").read_text())["form"]
            text, _ = document_text(parse_filing(matches[0].read_bytes(), form))
            texts[q.accession] = _normalize(text)

        for quote in q.evidence:
            if _normalize(quote) not in texts[q.accession]:
                problems.append(f"{where}: evidence not found in filing: {quote[:80]!r}")
    return problems
