import hashlib

import numpy as np
import pytest

from filings_qa.dense import DenseIndex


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


DOCS = [
    "apple iphone revenue grew",
    "jpmorgan net interest income rose",
    "risk factors include tariffs and supply constraints",
]


@pytest.fixture
def index():
    idx = DenseIndex(HashEmbedder())
    idx.add(DOCS)
    return idx


def test_vectors_are_unit_length(index):
    assert np.allclose(np.linalg.norm(index.vectors, axis=1), 1.0)


def test_search_ranks_most_similar_first(index):
    top_id, top_score = index.search("net interest income", k=3)[0]
    assert top_id == 1
    assert top_score > 0.5


def test_search_returns_k_sorted(index):
    results = index.search("tariffs", k=2)
    assert len(results) == 2
    assert results[0][1] >= results[1][1]


def test_add_in_batches_appends(index):
    index.add(["another chunk about dividends"])
    assert len(index) == 4
    assert index.search("dividends", k=1)[0][0] == 3


def test_empty_index_returns_nothing():
    assert DenseIndex(HashEmbedder()).search("anything") == []


def test_save_and_load_round_trip(index, tmp_path):
    index.save(tmp_path)
    loaded = DenseIndex.load(tmp_path, HashEmbedder())
    assert np.array_equal(loaded.vectors, index.vectors)


def test_load_rejects_a_different_model(index, tmp_path):
    index.save(tmp_path)
    other = HashEmbedder()
    other.name = "other-model"
    with pytest.raises(ValueError, match="built with hash-test"):
        DenseIndex.load(tmp_path, other)
