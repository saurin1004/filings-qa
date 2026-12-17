"""Dense (embedding) index.

Vectors are L2-normalized and searched by brute-force dot product. With a few
thousand chunks per filing set that is a single matrix-vector product, well
under a millisecond, so a vector database would add moving parts without
making anything faster at this scale.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# fastembed's default cache is the system temp dir, which macOS clears.
MODEL_CACHE = Path("data/models")


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """Local ONNX embeddings via fastembed (no GPU or PyTorch needed)."""

    def __init__(
        self, name: str = DEFAULT_MODEL, batch_size: int = 32, cache_dir: Path = MODEL_CACHE
    ) -> None:
        from fastembed import TextEmbedding  # imported lazily: loads the model

        self.name = name
        self.batch_size = batch_size
        self._model = TextEmbedding(name, cache_dir=str(cache_dir))

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.passage_embed(list(texts), batch_size=self.batch_size)
        return np.asarray(list(vectors), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # query_embed adds BGE's retrieval instruction prefix to the query.
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.vectors)

    def add(self, texts: Sequence[str]) -> None:
        new = _normalize(self.embedder.embed_passages(texts))
        self.vectors = new if len(self.vectors) == 0 else np.vstack([self.vectors, new])

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        if len(self.vectors) == 0:
            return []
        query_vec = _normalize(self.embedder.embed_query(query))
        sims = self.vectors @ query_vec
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "dense.json").write_text(json.dumps({"model": self.embedder.name}))

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> DenseIndex:
        directory = Path(directory)
        saved_model = json.loads((directory / "dense.json").read_text())["model"]
        if saved_model != embedder.name:
            raise ValueError(f"index was built with {saved_model}, not {embedder.name}")
        index = cls(embedder)
        index.vectors = np.load(directory / "vectors.npy")
        return index
