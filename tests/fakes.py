"""Test doubles shared across test modules."""

import hashlib

import numpy as np


class HashEmbedder:
    """Deterministic bag-of-words vectors: shared words -> similar vectors."""

    name = "hash-test"

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(64, dtype=np.float32)
        for word in text.lower().split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        return vec

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)
