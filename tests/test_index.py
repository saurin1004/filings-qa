import json

import pytest
from fakes import HashEmbedder

from filings_qa.chunk import Chunk, FilingMeta
from filings_qa.index import STRATEGIES, Searcher, build, chunk_corpus, index_text

LOREM = "Filler sentence for length. " * 30

HTML = f"""<html><body>
<div>Item 1. Business</div><p>{LOREM}</p>
<div>Item 7. Management's Discussion and Analysis</div>
<div>Gross Margin</div>
<p>Total gross margin percentage was 48.8 percent this year. {LOREM}</p>
<div>Research and Development</div>
<p>R&amp;D expense increased due to artificial intelligence investments. {LOREM}</p>
</body></html>"""


@pytest.fixture
def raw_dir(tmp_path):
    folder = tmp_path / "raw" / "AAPL"
    folder.mkdir(parents=True)
    (folder / "10-K_2026-09-26_acc-1.htm").write_text(HTML)
    meta = {"ticker": "AAPL", "form": "10-K", "report_date": "2026-09-26", "accession": "acc-1"}
    (folder / "10-K_2026-09-26_acc-1.json").write_text(json.dumps(meta))
    return tmp_path / "raw"


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_chunk_corpus_runs_every_strategy(raw_dir, strategy):
    chunks = chunk_corpus(raw_dir, strategy)
    assert chunks and all(c.strategy == strategy for c in chunks)
    assert {c.meta.ticker for c in chunks} == {"AAPL"}


def test_index_text_names_the_company():
    meta = FilingMeta("AAPL", "10-K", "2026", "a")
    chunk = Chunk("the Company grew", meta, "Item 7", "", None, 0, 16, "fixed")
    assert index_text(chunk) == "Apple Inc. | AAPL 10-K (2026) > Item 7\nthe Company grew"


def test_build_then_search_round_trip(raw_dir, tmp_path):
    chunks = chunk_corpus(raw_dir, "subheading")
    out = tmp_path / "index"
    build(chunks, out, HashEmbedder())

    searcher = Searcher.load(out, HashEmbedder())
    assert len(searcher.chunks) == len(chunks)

    top, _ = searcher.search("Apple gross margin percentage", method="bm25", k=1)[0]
    assert "48.8 percent" in top.text
    assert top.subheading and "Gross Margin" in top.subheading

    dense_hits = searcher.search("artificial intelligence investments", method="dense", k=3)
    assert any("artificial intelligence" in c.text for c, _ in dense_hits)


def test_unknown_method(raw_dir, tmp_path):
    build(chunk_corpus(raw_dir, "fixed"), tmp_path / "i", HashEmbedder())
    with pytest.raises(ValueError):
        Searcher.load(tmp_path / "i", HashEmbedder()).search("x", method="magic")
