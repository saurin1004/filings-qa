import pytest

from filings_qa.chunk import FilingMeta, document_text, fixed_size, section_aware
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
