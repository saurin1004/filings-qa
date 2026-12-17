"""BM25 keyword index.

Written out rather than pulled from a library because the tokenizer matters
for filings: "$478,834", "10-K", "CET1" and "1.83%" must survive as tokens,
since numeric and acronym questions are exactly where dense embeddings are weak.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

# Order matters: joined terms first ("10-K", "S&P", "non-investment"), then
# numbers with internal commas/dots ("478,834", "1.83"), then plain words.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-&][a-z0-9]+)+|\d+(?:[.,]\d+)*|[a-z0-9]+")
POSSESSIVE_RE = re.compile(r"'s\b")

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the "
    "this to was were which with what how did does do".split()
)


def tokenize(text: str) -> list[str]:
    text = POSSESSIVE_RE.sub("", text.lower().replace("’", "'"))
    return [t for t in TOKEN_RE.findall(text) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

    def add(self, texts: Sequence[str]) -> None:
        for text in texts:
            freqs = Counter(tokenize(text))
            self.doc_freqs.append(freqs)
            self.doc_lens.append(sum(freqs.values()))
            self.df.update(freqs.keys())

    def __len__(self) -> int:
        return len(self.doc_freqs)

    def idf(self, term: str) -> float:
        # Lucene-style idf: always positive, so very common terms never subtract.
        n = len(self.doc_freqs)
        return math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        avg_len = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        idfs = {t: self.idf(t) for t in set(terms) if t in self.df}
        out = []
        for freqs, length in zip(self.doc_freqs, self.doc_lens, strict=True):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / avg_len) if avg_len else self.k1
            for term in terms:
                tf = freqs.get(term)
                if tf:
                    score += idfs[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k (doc index, score) pairs with score > 0, best first."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        return sorted(scored, key=lambda pair: -pair[1])[:k]

    def save(self, path: Path) -> None:
        data = {"k1": self.k1, "b": self.b, "docs": [dict(f) for f in self.doc_freqs]}
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        data = json.loads(Path(path).read_text())
        index = cls(data["k1"], data["b"])
        for freqs in data["docs"]:
            counter = Counter(freqs)
            index.doc_freqs.append(counter)
            index.doc_lens.append(sum(counter.values()))
            index.df.update(counter.keys())
        return index
