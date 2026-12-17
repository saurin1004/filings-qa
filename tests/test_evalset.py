import json

import pytest

from filings_qa.evalset import Question, load_questions, validate

HTML = b"""<html><body>
<div>Item 7. Management's Discussion and Analysis</div>
<p>Total net sales were $416,161 million, up 6%.</p>
<p>The Company\xe2\x80\x99s gross margin was 46.9%.</p>
</body></html>"""


@pytest.fixture
def raw_dir(tmp_path):
    (tmp_path / "AAPL").mkdir()
    (tmp_path / "AAPL" / "10-K_2026-09-26_acc-1.htm").write_bytes(HTML)
    (tmp_path / "AAPL" / "10-K_2026-09-26_acc-1.json").write_text(json.dumps({"form": "10-K"}))
    return tmp_path


def q(**overrides):
    base = dict(
        id="aapl-1",
        question="What were Apple's total net sales?",
        type="numeric",
        ticker="AAPL",
        accession="acc-1",
        answer="$416,161 million",
        evidence=["Total net sales were $416,161 million"],
    )
    return Question(**{**base, **overrides})


def test_valid_question_passes(raw_dir):
    assert validate([q()], raw_dir) == []


def test_evidence_match_ignores_whitespace_case_and_curly_quotes(raw_dir):
    quote = "the company's   GROSS margin\nwas 46.9%"
    assert validate([q(evidence=[quote])], raw_dir) == []


def test_missing_evidence_is_reported(raw_dir):
    problems = validate([q(evidence=["Total net sales were $1 million"])], raw_dir)
    assert len(problems) == 1 and "evidence not found" in problems[0]


def test_structural_problems(raw_dir):
    problems = validate(
        [
            q(),
            q(),  # duplicate id
            q(id="x", type="opinion"),
            q(id="y", evidence=[]),
            q(id="z", type="unanswerable", evidence=["something"]),
            q(id="w", accession="nope"),
        ],
        raw_dir,
    )
    joined = "\n".join(problems)
    for expected in ["duplicate id", "unknown type", "needs accession", "no evidence", "not in"]:
        assert expected in joined


def test_unanswerable_needs_no_filing(raw_dir):
    question = q(id="u", type="unanswerable", accession=None, evidence=[], answer="Not in filings")
    assert validate([question], raw_dir) == []


def test_load_questions_reports_bad_line(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "a"}\n')
    with pytest.raises(ValueError, match="q.jsonl:1"):
        load_questions(path)
