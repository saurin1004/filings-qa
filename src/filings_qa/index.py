"""Build and load the search indexes for one chunking strategy.

Layout on disk (under data/index/<strategy>/):
    chunks.jsonl   one chunk per line, same order as both indexes
    bm25.json      keyword index
    vectors.npy    embeddings, plus dense.json naming the model

Both indexes see the chunk text prefixed with a header naming the company and
where the chunk sits. Filing text says "the Company" or "the Firm", almost
never "Apple" or "JPMorgan", so without the header a question that names the
company has nothing to match on.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

from filings_qa.bm25 import BM25Index
from filings_qa.chunk import Chunk, FilingMeta, fixed_size, section_aware, subheading_aware
from filings_qa.dense import DenseIndex, Embedder
from filings_qa.parse import Section, parse_filing

STRATEGIES: dict[str, Callable[[Sequence[Section], FilingMeta], list[Chunk]]] = {
    "fixed": fixed_size,
    "section": section_aware,
    "subheading": subheading_aware,
}

COMPANY_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft",
    "JPM": "JPMorgan Chase",
    "TSLA": "Tesla",
    "JNJ": "Johnson & Johnson",
    "XOM": "Exxon Mobil",
    "AMZN": "Amazon",
    "NVDA": "NVIDIA",
    "PFE": "Pfizer",
    "WMT": "Walmart",
}


def iter_filings(raw_dir: Path) -> Iterator[tuple[FilingMeta, list[Section]]]:
    for html_path in sorted(Path(raw_dir).glob("*/*.htm")):
        data = json.loads(html_path.with_suffix(".json").read_text())
        yield FilingMeta.from_dict(data), parse_filing(html_path.read_bytes(), data["form"])


def chunk_corpus(raw_dir: Path, strategy: str) -> list[Chunk]:
    chunker = STRATEGIES[strategy]
    chunks: list[Chunk] = []
    for meta, sections in iter_filings(raw_dir):
        chunks.extend(chunker(sections, meta))
    return chunks


def index_text(chunk: Chunk) -> str:
    company = COMPANY_NAMES.get(chunk.meta.ticker, chunk.meta.ticker)
    return f"{company} | {chunk.citation}\n{chunk.text}"


def _chunk_to_dict(chunk: Chunk) -> dict:
    return asdict(chunk)


def _chunk_from_dict(data: dict) -> Chunk:
    return Chunk(**{**data, "meta": FilingMeta(**data["meta"])})


def build(chunks: Sequence[Chunk], out_dir: Path, embedder: Embedder) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = [index_text(c) for c in chunks]

    with (out_dir / "chunks.jsonl").open("w") as f:
        for chunk in chunks:
            f.write(json.dumps(_chunk_to_dict(chunk), ensure_ascii=False) + "\n")

    bm25 = BM25Index()
    bm25.add(texts)
    bm25.save(out_dir / "bm25.json")

    dense = DenseIndex(embedder)
    dense.add(texts)
    dense.save(out_dir)


class Searcher:
    def __init__(self, chunks: list[Chunk], bm25: BM25Index, dense: DenseIndex) -> None:
        if not (len(chunks) == len(bm25) == len(dense)):
            raise ValueError("chunks and indexes are out of sync; rebuild the index")
        self.chunks = chunks
        self.bm25 = bm25
        self.dense = dense

    @classmethod
    def load(cls, index_dir: Path, embedder: Embedder) -> Searcher:
        index_dir = Path(index_dir)
        lines = (index_dir / "chunks.jsonl").read_text().splitlines()
        chunks = [_chunk_from_dict(json.loads(line)) for line in lines]
        return cls(
            chunks,
            BM25Index.load(index_dir / "bm25.json"),
            DenseIndex.load(index_dir, embedder),
        )

    def search(self, query: str, method: str = "bm25", k: int = 5) -> list[tuple[Chunk, float]]:
        if method == "bm25":
            hits = self.bm25.search(query, k)
        elif method == "dense":
            hits = self.dense.search(query, k)
        else:
            raise ValueError(f"unknown method {method!r}")
        return [(self.chunks[i], score) for i, score in hits]
