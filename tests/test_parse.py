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
