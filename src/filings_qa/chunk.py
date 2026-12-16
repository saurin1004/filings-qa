"""Split parsed filings into chunks for retrieval.

Strategies are kept side by side so the eval set can decide between them:

- fixed_size: sliding window over the whole filing, ignores structure (baseline)
- section_aware: same windows, but restarted at every Item so no chunk mixes
  two sections (e.g. the end of Risk Factors with the start of Properties)
- subheading_aware: within each Item, splits at sub-headings ("Gross Margin",
  "Note 12 – Allowance for credit losses") and records them on the chunk. Needed
  for filings like JPM's, where the whole annual report sits under one Item.

All chunk offsets are character positions in the filing's document text, i.e.
the parsed sections joined by blank lines (see `document_text`). That gives one
coordinate system for every strategy, so citations can point back into it.
"""

from __future__ import annotations

import re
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


MAX_HEADING_CHARS = 90
MAX_HEADING_WORDS = 12
MAX_LABELS_PER_CHUNK = 3
NOTE_HEADING_RE = re.compile(r"^Note \d+\s*[–—-]\s*\S")
ACRONYM_DEF_RE = re.compile(r"^[A-Z0-9&./-]{2,}:\s")  # glossary rows like "CRO: Chief Risk Officer"
DATE_RE = re.compile(r"^[A-Z][a-z]+ \d{1,2}, \d{4}$")
FOOTNOTE_MARK_RE = re.compile(r"\([a-z]\)$")  # table row labels like "Revenue (a)"


def is_subheading(line: str, next_line: str) -> bool:
    """Short title-like line followed by longer text.

    Tuned on AAPL and JPM filings: catches "Segment Operating Performance",
    "CONSOLIDATED RESULTS OF OPERATIONS", "Note 5 – Derivative instruments".
    """
    return (
        len(line) <= MAX_HEADING_CHARS
        and len(line.split()) <= MAX_HEADING_WORDS
        and line[:1].isupper()
        and "|" not in line
        and not line.endswith((".", ",", ";", ":"))
        and not re.fullmatch(r"[\d\W]+", line)
        and not ACRONYM_DEF_RE.match(line)
        and not DATE_RE.match(line)
        and not FOOTNOTE_MARK_RE.search(line)
        # body text should follow; major headings are often followed by a minor one
        and (len(next_line) > len(line) or _is_major(line))
    )


def _is_major(heading: str) -> bool:
    letters = [c for c in heading if c.isalpha()]
    all_caps = len(letters) >= 4 and all(c.isupper() for c in letters)
    return all_caps or bool(NOTE_HEADING_RE.match(heading))


def _heading_blocks(text: str, start: int, end: int) -> list[tuple[int, int, str | None]]:
    """Split text[start:end] at sub-headings into (start, end, label) blocks.

    The label is "MAJOR > minor" when a major heading (ALL CAPS or "Note N –")
    is in effect, so "Revenue" under "CONSOLIDATED RESULTS OF OPERATIONS" is
    distinguishable from "Revenue" under a business segment.
    """
    lines = text[start:end].split("\n")
    offsets = []
    pos = start
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    blocks: list[tuple[int, int, str | None]] = []
    block_start, label = start, None
    major: str | None = None
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not is_subheading(line.strip(), nxt.strip()):
            continue
        heading = line.strip()
        if offsets[i] > block_start:
            blocks.append((block_start, offsets[i], label))
        if _is_major(heading):
            major, label = heading, heading
        else:
            label = f"{major} > {heading}" if major else heading
        block_start = offsets[i]
    blocks.append((block_start, end, label))
    return blocks


def _join_labels(labels: list[str | None]) -> str | None:
    unique = list(dict.fromkeys(label for label in labels if label))
    if not unique:
        return None
    # "NOTE 4 > Hedges", "NOTE 4 > Derivatives" -> "NOTE 4 > Hedges / Derivatives"
    majors = {label.split(" > ", 1)[0] for label in unique if " > " in label}
    prefix = ""
    if len(majors) == 1 and all(label.startswith(f"{next(iter(majors))} > ") for label in unique):
        prefix = next(iter(majors)) + " > "
        unique = [label[len(prefix) :] for label in unique]
    shown = unique[:MAX_LABELS_PER_CHUNK]
    extra = len(unique) - len(shown)
    return prefix + " / ".join(shown) + (f" (+{extra} more)" if extra else "")


def subheading_aware(
    sections: Sequence[Section], meta: FilingMeta, size: int = 1500, overlap: int = 200
) -> list[Chunk]:
    """Chunks that follow sub-heading blocks inside each Item.

    Consecutive short blocks are packed together up to `size` (a chunk may then
    carry a few sub-headings, e.g. "Americas / Europe / Greater China"); a block
    longer than `size` is windowed with overlap and every window keeps its label.
    """
    text, spans = document_text(sections)
    chunks: list[Chunk] = []

    def emit(start: int, end: int, label: str | None, sec: Section) -> None:
        start, end = _strip_span(text, start, end)
        if start < end:
            chunks.append(
                Chunk(text[start:end], meta, sec.key, sec.title, label, start, end, "subheading")
            )

    for span in spans:
        sec = span.section
        group: list[tuple[int, int, str | None]] = []
        for block in _heading_blocks(text, span.start, span.end):
            b_start, b_end, label = block
            if group and b_end - group[0][0] > size:
                emit(group[0][0], group[-1][1], _join_labels([g[2] for g in group]), sec)
                group = []
            if b_end - b_start > size:
                for w_start, w_end in _windows(text, b_start, b_end, size, overlap):
                    emit(w_start, w_end, label, sec)
            else:
                group.append(block)
        if group:
            emit(group[0][0], group[-1][1], _join_labels([g[2] for g in group]), sec)
    return chunks
