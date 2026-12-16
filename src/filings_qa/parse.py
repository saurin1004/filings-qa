"""Turn a filing's HTML into clean text split by Item sections.

Filings are inline-XBRL HTML: thousands of nested spans, a hidden XBRL header,
financial tables built from one-character cells ("$", ")"), and a table of
contents that repeats every Item heading. This module handles those so that
later chunks carry a section label (e.g. "Item 1A") for citations.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

BLOCK_TAGS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]

ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b[\s.:\-–—]*(.*)$", re.IGNORECASE)
PART_RE = re.compile(r"^part\s+(i{1,3}|iv)\b", re.IGNORECASE)
MAX_HEADING_LEN = 200
MIN_UNLABELED_LEN = 2000

# "Risk Factors. | 202" or "| 9-31": a table-of-contents row ending in a page number
TOC_LINE_RE = re.compile(r"\|\s*\d{1,3}(-\d{1,3})?$")
# Page furniture: bare page numbers, running "Part II" / "Parts I and II" headers,
# and footers naming the form with a page number at either end.
PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
RUNNING_PART_RE = re.compile(r"^parts?\s+(i{1,3}|iv)\b", re.IGNORECASE)
FOOTER_FORM_RE = re.compile(r"\b(19|20)\d{2}\s+form\s+10-[kq]\b", re.IGNORECASE)
FOOTER_PAGE_RE = re.compile(r"^\d{1,3}\s*\||\|\s*\d{1,3}$")

TEN_Q_PART_BY_TITLE = [
    ("financial statements", "Part I"),
    ("management", "Part I"),
    ("quantitative and qualitative", "Part I"),
    ("controls and procedures", "Part I"),
    ("legal proceedings", "Part II"),
    ("risk factors", "Part II"),
    ("unregistered sales", "Part II"),
    ("defaults upon", "Part II"),
    ("mine safety", "Part II"),
    ("other information", "Part II"),
    ("exhibits", "Part II"),
]

TEN_K_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}


@dataclass(frozen=True)
class Section:
    key: str  # "Item 1A" for 10-K, "Part II Item 1A" for 10-Q, "Cover" for preamble
    title: str
    text: str


def html_to_text(html: str | bytes) -> str:
    # Filings start with an <?xml?> declaration but are HTML; the HTML parser is what we want.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(lambda t: t.name and t.name.lower() == "ix:header"):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.IGNORECASE)):
        tag.decompose()

    for table in soup.find_all("table"):
        table.replace_with(NavigableString("\n" + _table_to_text(table) + "\n"))

    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after("\n")

    text = soup.get_text().replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _table_to_text(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            c.get_text(" ", strip=True).replace("\xa0", " ") for c in tr.find_all(["td", "th"])
        ]
        cells = _merge_symbol_cells([c for c in cells if c])
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _merge_symbol_cells(cells: list[str]) -> list[str]:
    """Join '$' onto the following cell and ')' / '%' onto the preceding one."""
    merged: list[str] = []
    prefix = ""
    for cell in cells:
        if cell in {"$", "("}:
            prefix += cell
            continue
        if cell in {")", "%", ")%"} and merged:
            merged[-1] += cell
            continue
        merged.append(prefix + cell)
        prefix = ""
    return merged


def _looks_like_heading(rest: str) -> bool:
    """'Item 7. Management's...' is a heading; 'Item 7 of this report...' is a reference."""
    rest = rest.lstrip(" |")
    return not rest or not rest[0].islower()


def _clean_title(rest: str) -> str:
    # TOC rows come through as "Risk Factors | 12": drop the pipes and page number.
    title = re.sub(r"\s*\|\s*", " ", rest).strip()
    return re.sub(r"\s+\d{1,3}(-\d{1,3})?$", "", title)


def _is_toc_line(line: str) -> bool:
    return bool(TOC_LINE_RE.search(line))


def _is_toc_block(body: str) -> bool:
    lines = body.splitlines()
    return bool(lines) and sum(map(_is_toc_line, lines)) / len(lines) > 0.5


def _strip_page_furniture(body: str) -> str:
    """Drop page numbers, running headers ("Part I") and footers like
    "Apple Inc. | 2025 Form 10-K | 18"."""
    kept = [line for line in body.splitlines() if not _is_furniture(line)]
    return "\n".join(kept).strip()


def _is_furniture(line: str) -> bool:
    if PAGE_NUMBER_RE.match(line):
        return True
    if len(line) < 60 and RUNNING_PART_RE.match(line):
        return True
    return len(line) < 100 and bool(FOOTER_FORM_RE.search(line) and FOOTER_PAGE_RE.search(line))


def _ten_q_part(title: str, tracked: str) -> str:
    """10-Q item titles are standardized, so they say which Part an item is in more
    reliably than the last "Part" heading (which some filers only print in the TOC)."""
    lowered = title.lower()
    for words, part in TEN_Q_PART_BY_TITLE:
        if lowered.startswith(words):
            return part
    return tracked


def split_sections(text: str, form: str) -> list[Section]:
    """Split filing text at Item headings.

    Each Item heading appears at least twice (table of contents + body). We cut
    at every heading and keep the longest segment for each key, which is the
    body. TOC rows (ending in a page number) are cut points only: anything long
    that follows one has no Item heading of its own and is kept as "Unlabeled"
    rather than credited to the wrong Item.
    """
    lines = text.splitlines()
    is_10q = form.upper().startswith("10-Q")
    part = ""
    starts: list[tuple[int, str | None, str]] = []  # (line index, key or None for TOC, title)

    for i, line in enumerate(lines):
        if len(line) > MAX_HEADING_LEN:
            continue
        if m := PART_RE.match(line):
            part = f"Part {m.group(1).upper()}"
            continue
        if (m := ITEM_RE.match(line)) and _looks_like_heading(m.group(2)):
            if _is_toc_line(line):
                starts.append((i, None, ""))
                continue
            number = m.group(1).upper()
            title = _clean_title(m.group(2))
            key = f"Item {number}"
            if is_10q:
                key = f"{_ten_q_part(title, part)} {key}".strip()
            elif not title:
                title = TEN_K_TITLES.get(number, "")
            starts.append((i, key, title))

    best: dict[str, tuple[int, Section]] = {}
    unlabeled: list[tuple[int, Section]] = []
    if starts and starts[0][0] > 0:
        if cover := _strip_page_furniture("\n".join(lines[: starts[0][0]])):
            best["Cover"] = (0, Section("Cover", "", cover))

    for n, (start, key, title) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        body = _strip_page_furniture("\n".join(lines[start + 1 : end]))
        if not body or _is_toc_block(body):
            continue
        if key is None:
            if len(body) >= MIN_UNLABELED_LEN:
                unlabeled.append((start, Section("Unlabeled", "", body)))
            continue
        if key not in best or len(body) > len(best[key][1].text):
            best[key] = (start, Section(key, title, body))

    ordered = sorted([*best.values(), *unlabeled], key=lambda pair: pair[0])
    return [section for _, section in ordered]


def parse_filing(html: str | bytes, form: str) -> list[Section]:
    return split_sections(html_to_text(html), form)
