import pytest

from filings_qa.bm25 import BM25Index, tokenize

DOCS = [
    "Total net sales | $478,834 | 15% | $416,161",
    "The Standardized CET1 ratio was 14.6% at year-end.",
    "Research and development expense increased due to investments in artificial intelligence.",
    "Greater China net sales increased due to higher net sales of iPhone and Mac.",
    "The Company filed its Form 10-K with the SEC.",
]


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add(DOCS)
    return idx


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Total net sales | $478,834", ["total", "net", "sales", "478,834"]),
        ("CET1 ratio was 14.6%", ["cet1", "ratio", "14.6"]),
        ("Form 10-K filed", ["form", "10-k", "filed"]),
        ("S&P 500 Index", ["s&p", "500", "index"]),
        ("The Company’s margin", ["company", "margin"]),
    ],
)
def test_tokenize_keeps_numbers_and_acronyms(text, expected):
    assert tokenize(text) == expected


def test_exact_number_finds_its_row(index):
    assert index.search("478,834")[0][0] == 0


def test_acronym_query(index):
    assert index.search("What was the CET1 ratio?")[0][0] == 1


def test_rare_terms_outweigh_common_ones(index):
    # "net sales" appears in two docs; "China" in one
    assert index.search("net sales China")[0][0] == 3


def test_no_overlap_returns_nothing(index):
    assert index.search("dividend") == []


def test_longer_docs_are_length_normalized():
    idx = BM25Index()
    idx.add(["revenue grew", "revenue grew " + "filler words here " * 50])
    first, second = idx.scores("revenue")
    assert first > second


def test_save_and_load_round_trip(index, tmp_path):
    path = tmp_path / "bm25.json"
    index.save(path)
    loaded = BM25Index.load(path)
    assert len(loaded) == len(index)
    assert loaded.scores("CET1 ratio") == index.scores("CET1 ratio")
