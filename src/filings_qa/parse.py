"""Turn a filing's HTML into clean text split by Item sections.

Filings are inline-XBRL HTML: thousands of nested spans, a hidden XBRL header,
financial tables built from one-character cells ("$", ")"), and a table of
contents that repeats every Item heading. This module handles those so that
later chunks carry a section label (e.g. "Item 1A") for citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

BLOCK_TAGS = ["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]

ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b[\s.:\-–—]*(.*)$", re.IGNORECASE)
PART_RE = re.compile(r"^part\s+(i{1,3}|iv)\b", re.IGNORECASE)
MAX_HEADING_LEN = 200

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
    return re.sub(r"\s+\d{1,3}$", "", title)


def split_sections(text: str, form: str) -> list[Section]:
    """Split filing text at Item headings.

    Each Item heading appears at least twice (table of contents + body). We cut
    at every heading and keep the longest segment for each key, which is the
    body; TOC segments are only a line or two long.
    """
    lines = text.splitlines()
    is_10q = form.upper().startswith("10-Q")
    part = ""
    starts: list[tuple[int, str, str]] = []  # (line index, key, heading title)

    for i, line in enumerate(lines):
        if len(line) > MAX_HEADING_LEN:
            continue
        if m := PART_RE.match(line):
            part = f"Part {m.group(1).upper()}"
            continue
        if (m := ITEM_RE.match(line)) and _looks_like_heading(m.group(2)):
            number = m.group(1).upper()
            key = f"Item {number}"
            if is_10q and part:
                key = f"{part} {key}"
            title = _clean_title(m.group(2))
            if not title and not is_10q:
                title = TEN_K_TITLES.get(number, "")
            starts.append((i, key, title))

    best: dict[str, tuple[int, Section]] = {}
    if starts and starts[0][0] > 0:
        cover = "\n".join(lines[: starts[0][0]])
        best["Cover"] = (0, Section("Cover", "", cover))

    for n, (start, key, title) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        if key not in best or len(body) > len(best[key][1].text):
            best[key] = (start, Section(key, title, body))

    return [section for _, section in sorted(best.values(), key=lambda pair: pair[0])]


def parse_filing(html: str | bytes, form: str) -> list[Section]:
    return split_sections(html_to_text(html), form)
