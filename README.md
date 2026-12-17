# filings-qa

Question answering over SEC 10-K and 10-Q filings, with citations and an eval set.

Work in progress. See [docs/spec.md](docs/spec.md) for the plan.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env   # then fill in SEC_USER_AGENT
```

## Tests

```bash
.venv/bin/pytest
```

## Download filings

```bash
.venv/bin/filings-qa download            # 10 default companies, 2 10-Ks + 4 10-Qs each
.venv/bin/filings-qa download AAPL MSFT  # or pick tickers
```

## Eval set

`eval/questions.jsonl` holds 98 questions over the AAPL and JPM filings:

| Type | Count | What it tests |
|---|---|---|
| numeric | 59 | exact figures from tables and text |
| qualitative | 24 | explanations ("why did R&D increase?") |
| unanswerable | 15 | plausible questions the filings don't answer; the system should abstain |

Each answerable question stores the filing's accession number, the section, and
verbatim evidence quotes. `check-evalset` confirms every quote still appears in
the parsed filing:

```bash
.venv/bin/filings-qa check-evalset
```

Questions are marked `verified: false` until checked by hand against the filing.
