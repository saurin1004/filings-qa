import pytest

from filings_qa.chunk import (
    FilingMeta,
    _join_labels,
    document_text,
    fixed_size,
    is_subheading,
    section_aware,
    subheading_aware,
)
from filings_qa.parse import Section

META = FilingMeta("AAPL", "10-K", "2025-09-27", "0000320193-25-000079")

SECTIONS = [
    Section("Cover", "", "Apple Inc. annual report cover page."),
    Section("Item 1", "Business", "Company Background\n" + "The Company designs phones. " * 60),
    Section("Item 1A", "Risk Factors", "Macroeconomic Risks\n" + "Demand may fall. " * 80),
]


def test_document_text_spans_point_at_each_section():
    text, spans = document_text(SECTIONS)
    for span in spans:
        assert text[span.start : span.end] == span.section.text


def test_fixed_size_offsets_match_document_text():
    text, _ = document_text(SECTIONS)
    for chunk in fixed_size(SECTIONS, META, size=300, overlap=50):
        assert text[chunk.start : chunk.end] == chunk.text
        assert len(chunk.text) <= 300


def test_fixed_size_covers_everything_with_overlap():
    text, _ = document_text(SECTIONS)
    chunks = fixed_size(SECTIONS, META, size=300, overlap=50)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(text.rstrip())  # trailing whitespace is trimmed
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start < prev.end  # overlapping, so nothing falls in a gap


def test_fixed_size_does_not_cut_words():
    for chunk in fixed_size(SECTIONS, META, size=300, overlap=50):
        assert not chunk.text[0].isspace() and not chunk.text[-1].isspace()
        words = set(chunk.text.replace("\n", " ").split())
        assert words <= {
            "Apple", "Inc.", "annual", "report", "cover", "page.", "Company", "Background",
            "The", "designs", "phones.", "Macroeconomic", "Risks", "Demand", "may", "fall.",
        }  # fmt: skip


def test_fixed_size_labels_chunk_with_section_it_starts_in():
    chunks = fixed_size(SECTIONS, META, size=300, overlap=50)
    assert chunks[0].section_key == "Cover"
    assert chunks[-1].section_key == "Item 1A"
    # the baseline ignores structure, so some chunk straddles a section boundary
    assert any("phones." in c.text and "Demand" in c.text for c in chunks)


def test_citation_and_id():
    chunk = fixed_size(SECTIONS, META, size=300, overlap=50)[1]
    assert chunk.citation.startswith("AAPL 10-K (2025-09-27) > Item 1 Business")
    assert chunk.id == f"0000320193-25-000079:fixed:{chunk.start}"


def test_size_must_exceed_overlap():
    with pytest.raises(ValueError):
        fixed_size(SECTIONS, META, size=100, overlap=100)


def test_section_aware_never_crosses_sections():
    text, spans = document_text(SECTIONS)
    chunks = section_aware(SECTIONS, META, size=300, overlap=50)
    for chunk in chunks:
        span = next(s for s in spans if s.section.key == chunk.section_key)
        assert span.start <= chunk.start and chunk.end <= span.end
        assert text[chunk.start : chunk.end] == chunk.text
        assert len(chunk.text) <= 300
    assert not any("phones." in c.text and "Demand" in c.text for c in chunks)


def test_section_aware_keeps_short_sections_whole():
    chunks = section_aware(SECTIONS, META, size=300, overlap=50)
    cover = [c for c in chunks if c.section_key == "Cover"]
    assert [c.text for c in cover] == ["Apple Inc. annual report cover page."]


def test_section_aware_covers_each_section_to_its_end():
    _, spans = document_text(SECTIONS)
    chunks = section_aware(SECTIONS, META, size=300, overlap=50)
    for span in spans:
        own = [c for c in chunks if c.section_key == span.section.key]
        assert own[0].start == span.start
        assert own[-1].end == span.start + len(span.section.text.rstrip())


def test_section_aware_skips_empty_sections():
    sections = [*SECTIONS, Section("Item 6", "Reserved", "")]
    assert all(c.section_key != "Item 6" for c in section_aware(sections, META))


# Shaped like JPM's 10-K: the whole annual report sits under Item 15.
JPM_LIKE = [
    Section(
        "Item 15",
        "Exhibits, Financial Statement Schedules.",
        "\n".join(
            [
                "CONSOLIDATED RESULTS OF OPERATIONS",
                "Revenue",
                "Total net revenue was $182.4 billion, up 3%. " * 5,
                "Noninterest expense",
                "Noninterest expense was $91.8 billion, up 5%. " * 5,
                "Note 12 – Allowance for credit losses",
                "Revenue",
                "The allowance increased due to card loan growth. " * 40,
                "CRO: Chief Risk Officer",
            ]
        ),
    )
]
JPM_META = FilingMeta("JPM", "10-K", "2025-12-31", "0001628280-26-008131")


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Segment Operating Performance", True),
        ("CONSOLIDATED RESULTS OF OPERATIONS", True),
        ("Note 5 – Derivative instruments", True),
        ("The Company designs phones.", False),  # sentence
        ("Net sales | $391,035", False),  # table row
        ("CRO: Chief Risk Officer", False),  # glossary
        ("November 3, 2026", False),  # date
        ("Equity and equity-related (c)", False),  # footnoted table label
        ("2025", False),
    ],
)
def test_is_subheading(line, expected):
    assert (
        is_subheading(line, "A much longer line of body text follows the heading here.") is expected
    )


def test_heading_followed_by_shorter_line_is_not_a_heading():
    assert not is_subheading("Total revenue", "$5")


def test_subheading_labels_include_major_heading():
    chunks = subheading_aware(JPM_LIKE, JPM_META, size=600, overlap=100)
    labels = [c.subheading for c in chunks]
    assert "CONSOLIDATED RESULTS OF OPERATIONS > Revenue" in labels[0]
    # same minor heading under a different major heading stays distinguishable
    assert "Note 12 – Allowance for credit losses > Revenue" in labels


def test_subheading_chunks_stay_in_section_and_match_offsets():
    text, spans = document_text(JPM_LIKE + SECTIONS)
    for chunk in subheading_aware(JPM_LIKE + SECTIONS, JPM_META, size=600, overlap=100):
        assert text[chunk.start : chunk.end] == chunk.text
        assert len(chunk.text) <= 600
        span = next(s for s in spans if s.section.key == chunk.section_key)
        assert span.start <= chunk.start and chunk.end <= span.end


def test_short_blocks_are_packed_and_long_blocks_windowed():
    chunks = subheading_aware(JPM_LIKE, JPM_META, size=600, overlap=100)
    note = [c for c in chunks if c.subheading == "Note 12 – Allowance for credit losses > Revenue"]
    assert len(note) > 1  # 2000-char block split into overlapping windows
    assert all("allowance increased" in c.text for c in note)
    assert len(chunks) < len(fixed_size(JPM_LIKE, JPM_META, size=200, overlap=50))


def test_citation_includes_subheading():
    chunk = subheading_aware(JPM_LIKE, JPM_META, size=600, overlap=100)[0]
    assert chunk.citation.startswith(
        "JPM 10-K (2025-12-31) > Item 15 Exhibits, Financial Statement Schedules. > "
        "CONSOLIDATED RESULTS OF OPERATIONS"
    )


def test_join_labels_shares_major_heading_and_caps_count():
    assert _join_labels(["NOTE 4 > Hedges", "NOTE 4 > Derivatives", None]) == (
        "NOTE 4 > Hedges / Derivatives"
    )
    assert _join_labels(["Americas", "Europe", "Japan", "Greater China"]) == (
        "Americas / Europe / Japan (+1 more)"
    )
    assert _join_labels([None]) is None
