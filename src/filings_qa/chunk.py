"""Split parsed filings into chunks for retrieval.

Strategies are kept side by side so the eval set can decide between them:

- fixed_size: sliding window over the whole filing, ignores structure (baseline)
- section_aware: same windows, but restarted at every Item so no chunk mixes
  two sections (e.g. the end of Risk Factors with the start of Properties)

All chunk offsets are character positions in the filing's document text, i.e.
the parsed sections joined by blank lines (see `document_text`). That gives one
coordinate system for every strategy, so citations can point back into it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from filings_qa.parse import Section

SECTION_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class FilingMeta:
    ticker: str
    form: str
    report_date: str
    accession: str

    @classmethod
    def from_dict(cls, data: dict) -> FilingMeta:
        return cls(data["ticker"], data["form"], data["report_date"], data["accession"])


@dataclass(frozen=True)
class SectionSpan:
    section: Section
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    text: str
    meta: FilingMeta
    section_key: str
    section_title: str
    subheading: str | None
    start: int
    end: int
    strategy: str

    @property
    def id(self) -> str:
        return f"{self.meta.accession}:{self.strategy}:{self.start}"

    @property
    def citation(self) -> str:
        parts = [f"{self.meta.ticker} {self.meta.form} ({self.meta.report_date})", self.section_key]
        if self.section_title:
            parts[-1] += f" {self.section_title}"
        if self.subheading:
            parts.append(self.subheading)
        return " > ".join(parts)


def document_text(sections: Sequence[Section]) -> tuple[str, list[SectionSpan]]:
    spans = []
    pos = 0
    for section in sections:
        spans.append(SectionSpan(section, pos, pos + len(section.text)))
        pos += len(section.text) + len(SECTION_SEPARATOR)
    return SECTION_SEPARATOR.join(s.text for s in sections), spans


def _section_at(spans: Sequence[SectionSpan], offset: int) -> Section:
    for span in reversed(spans):
        if span.start <= offset:
            return span.section
    return spans[0].section


def _window_end(text: str, start: int, size: int, limit: int) -> int:
    """End of a window starting at `start`, pulled back to a line break or space
    in its last 20% so words and (ideally) lines aren't cut in half."""
    end = min(start + size, limit)
    if end == limit:
        return end
    floor = start + int(size * 0.8)
    for sep in ("\n", " "):
        cut = text.rfind(sep, floor, end)
        if cut > start:
            return cut
    return end


def _windows(text: str, start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """(start, end) windows covering text[start:end] with roughly `overlap` chars shared."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    windows = []
    pos = start
    while pos < end:
        stop = _window_end(text, pos, size, end)
        windows.append((pos, stop))
        if stop >= end:
            break
        nxt = max(stop - overlap, pos + 1)
        # start the next window on a word boundary
        space = text.find(" ", nxt, stop)
        pos = space + 1 if space != -1 else nxt
    return windows


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def fixed_size(
    sections: Sequence[Section], meta: FilingMeta, size: int = 1500, overlap: int = 200
) -> list[Chunk]:
    text, spans = document_text(sections)
    chunks = []
    for start, end in _windows(text, 0, len(text), size, overlap):
        start, end = _strip_span(text, start, end)
        if start == end:
            continue
        section = _section_at(spans, start)
        chunks.append(
            Chunk(text[start:end], meta, section.key, section.title, None, start, end, "fixed")
        )
    return chunks


def section_aware(
    sections: Sequence[Section], meta: FilingMeta, size: int = 1500, overlap: int = 200
) -> list[Chunk]:
    text, spans = document_text(sections)
    chunks = []
    for span in spans:
        sec = span.section
        for start, end in _windows(text, span.start, span.end, size, overlap):
            start, end = _strip_span(text, start, end)
            if start < end:
                chunks.append(
                    Chunk(text[start:end], meta, sec.key, sec.title, None, start, end, "section")
                )
    return chunks
