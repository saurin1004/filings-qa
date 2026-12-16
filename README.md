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
