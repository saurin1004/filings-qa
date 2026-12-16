from filings_qa.parse import html_to_text, parse_filing, split_sections

LOREM = "Body text sentence that repeats to make the section long. " * 20

TEN_K_HTML = f"""
<html><head><title>aapl-10k</title></head><body>
<div style="display:none"><ix:header>hidden xbrl facts dei:EntityRegistrantName</ix:header></div>
<div><span>Apple&#160;Inc.</span> <span>Annual Report</span></div>
<table>
  <tr><td>Item 1.</td><td>Business</td><td>1</td></tr>
  <tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>
  <tr><td>Item 7.</td><td>Management's Discussion and Analysis</td><td>20</td></tr>
</table>
<div>PART I</div>
<div><span>Item 1.</span><span> Business</span></div>
<p>{LOREM}</p>
<div>Item 1A.</div>
<div>Risk Factors</div>
<p>{LOREM}</p>
<p>See Item 7 of this report for more.</p>
<div>PART II</div>
<div>Item 7. Management's Discussion and Analysis</div>
<p>{LOREM}</p>
<table>
  <tr><td>Net sales</td><td>$</td><td>391,035</td><td></td><td>$</td><td>383,285</td></tr>
  <tr><td>Change</td><td></td><td>2</td><td>%</td><td>(</td><td>3</td><td>)%</td></tr>
</table>
</body></html>
"""


def test_html_to_text_drops_hidden_xbrl_and_nbsp():
    text = html_to_text(TEN_K_HTML)
    assert "EntityRegistrantName" not in text
    assert "Apple Inc." in text
    assert "aapl-10k" not in text


def test_tables_become_pipe_rows_with_symbols_merged():
    text = html_to_text(TEN_K_HTML)
    assert "Net sales | $391,035 | $383,285" in text
    assert "Change | 2% | (3)%" in text


def test_10k_sections_pick_body_over_table_of_contents():
    sections = parse_filing(TEN_K_HTML, "10-K")
    keys = [s.key for s in sections]

    assert keys == ["Cover", "Item 1", "Item 1A", "Item 7"]
    by_key = {s.key: s for s in sections}
    assert by_key["Item 1"].title == "Business"
    assert LOREM.strip() in by_key["Item 1"].text
    assert "391,035" in by_key["Item 7"].text


def test_heading_split_across_lines_falls_back_to_standard_title():
    by_key = {s.key: s for s in parse_filing(TEN_K_HTML, "10-K")}
    # "Item 1A." and "Risk Factors" are separate divs in the body
    assert by_key["Item 1A"].title == "Risk Factors"


def test_inline_item_reference_does_not_start_a_section():
    by_key = {s.key: s for s in parse_filing(TEN_K_HTML, "10-K")}
    assert "See Item 7 of this report" in by_key["Item 1A"].text


def test_10q_items_are_scoped_by_part():
    text = "\n".join(
        [
            "Quarterly report cover",
            "PART I - FINANCIAL INFORMATION",
            "Item 1. Financial Statements",
            "statements " * 30,
            "Item 1A. Not a real 10-Q part I item but numbered the same",
            "x",
            "PART II - OTHER INFORMATION",
            "Item 1. Legal Proceedings",
            "legal " * 30,
            "Item 1A. Risk Factors",
            "risk " * 30,
        ]
    )
    keys = [s.key for s in split_sections(text, "10-Q")]
    assert "Part I Item 1" in keys
    assert "Part II Item 1" in keys
    assert "Part II Item 1A" in keys


# Layouts below come from real filings (JPM 2025 10-K, JPM Q3 2026 10-Q, AAPL Q3 2026 10-Q).


def test_toc_rows_with_page_numbers_are_not_sections():
    text = "\n".join(
        [
            "Cover page",
            "Item 1. | Business . | 1",
            "Item 1A. | Risk Factors. | 9-31",
            "Item 1. Business.",
            "business " * 40,
            "Item 1A. Risk Factors.",
            "risk " * 40,
        ]
    )
    by_key = {s.key: s for s in split_sections(text, "10-K")}
    assert by_key["Item 1"].title == "Business."
    assert by_key["Item 1A"].text.startswith("risk")


def test_long_content_after_toc_is_unlabeled_not_credited_to_last_toc_item():
    # JPM 10-Qs list every Item in the TOC, then run MD&A and financials with no
    # Item heading; only Part I Items 3-4 and Part II get real headings at the end.
    mdna = "Net interest income increased. " * 100
    text = "\n".join(
        [
            "Cover page",
            "Item 2. | Management's Discussion and Analysis. | 3",
            "Item 6. | Exhibits. | 204",
            mdna,
            "Item 3. Quantitative and Qualitative Disclosures About Market Risk.",
            "Refer to the Market Risk Management section.",
            "Part II – Other Information",
            "Item 6. Exhibits.",
            "31.1 | Certification",
        ]
    )
    sections = split_sections(text, "10-Q")
    keys = [s.key for s in sections]
    assert keys == ["Cover", "Unlabeled", "Part I Item 3", "Part II Item 6"]
    assert sections[1].text == mdna.strip()


def test_10q_part_comes_from_item_title_when_part_heading_is_missing():
    # The "Part II" line seen last was in the TOC; the body's Item 3 is Part I.
    text = "\n".join(
        [
            "Part II – Other information",
            "Item 3. Quantitative and Qualitative Disclosures About Market Risk.",
            "market " * 20,
            "Item 3. Defaults Upon Senior Securities.",
            "None.",
        ]
    )
    keys = [s.key for s in split_sections(text, "10-Q")]
    assert keys == ["Part I Item 3", "Part II Item 3"]


def test_page_furniture_is_removed_from_section_text():
    text = "\n".join(
        [
            "Item 4. Mine Safety Disclosures.",
            "Not applicable.",
            "Apple Inc. | Q3 2026 Form 10-Q | 24",
            "328 | JPMorgan Chase & Co./2025 Form 10-K",
            "32",
            "Parts I and II",
            "PART II — OTHER INFORMATION",
        ]
    )
    (section,) = split_sections(text, "10-K")
    assert section.text == "Not applicable."
