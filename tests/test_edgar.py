import json

import httpx
import pytest
import respx

from filings_qa.edgar import SUBMISSIONS_PAGE_URL, SUBMISSIONS_URL, TICKERS_URL, EdgarClient

UA = "Test User test@example.com"

TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-Q", "10-K/A", "10-K", "8-K", "10-K"],
            "accessionNumber": [
                "a-1",
                "a-2",
                "0000320193-24-000123",
                "a-4",
                "0000320193-23-000106",
            ],
            "filingDate": ["2025-01-31", "2024-12-01", "2024-11-01", "2024-10-01", "2023-11-03"],
            "reportDate": ["2024-12-28", "2024-09-28", "2024-09-28", "2024-10-01", "2023-09-30"],
            "primaryDocument": [
                "q.htm",
                "ka.htm",
                "aapl-20240928.htm",
                "8k.htm",
                "aapl-20230930.htm",
            ],
        }
    }
}


@pytest.fixture
def client(tmp_path):
    return EdgarClient(UA, cache_dir=tmp_path, min_interval=0)


def test_rejects_user_agent_without_contact(tmp_path):
    with pytest.raises(ValueError):
        EdgarClient("my-bot", cache_dir=tmp_path)


@respx.mock
def test_cik_lookup_is_case_insensitive(client):
    respx.get(TICKERS_URL).respond(json=TICKERS)
    assert client.cik_for("aapl") == 320193


@respx.mock
def test_unknown_ticker(client):
    respx.get(TICKERS_URL).respond(json=TICKERS)
    with pytest.raises(ValueError, match="unknown ticker"):
        client.cik_for("NOPE")


@respx.mock
def test_list_filings_filters_form_and_skips_amendments(client):
    respx.get(TICKERS_URL).respond(json=TICKERS)
    respx.get(SUBMISSIONS_URL.format(cik=320193)).respond(json=SUBMISSIONS)

    filings = client.list_filings("AAPL", "10-K", limit=5)

    assert [f.accession for f in filings] == ["0000320193-24-000123", "0000320193-23-000106"]
    assert filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
    )


@respx.mock
def test_list_filings_respects_limit(client):
    respx.get(TICKERS_URL).respond(json=TICKERS)
    respx.get(SUBMISSIONS_URL.format(cik=320193)).respond(json=SUBMISSIONS)
    assert len(client.list_filings("AAPL", "10-K", limit=1)) == 1


def test_zero_limit_returns_nothing_without_requests(client):
    # respx is not active here, so any HTTP call would fail the test.
    assert client.list_filings("AAPL", "10-Q", limit=0) == []


@respx.mock
def test_download_writes_file_and_metadata_then_uses_cache(client, tmp_path):
    respx.get(TICKERS_URL).respond(json=TICKERS)
    respx.get(SUBMISSIONS_URL.format(cik=320193)).respond(json=SUBMISSIONS)
    filing = client.list_filings("AAPL", "10-K", limit=1)[0]
    doc_route = respx.get(filing.url).respond(content=b"<html>10-K</html>")

    path = client.download(filing)
    again = client.download(filing)

    assert path == again
    assert path.read_bytes() == b"<html>10-K</html>"
    assert json.loads(path.with_suffix(".json").read_text())["form"] == "10-K"
    assert doc_route.call_count == 1


@respx.mock
def test_http_errors_are_raised(client):
    respx.get(TICKERS_URL).respond(status_code=403)
    with pytest.raises(httpx.HTTPStatusError):
        client.cik_for("AAPL")


def _page(forms, prefix):
    n = len(forms)
    return {
        "form": forms,
        "accessionNumber": [f"{prefix}-{i}" for i in range(n)],
        "filingDate": ["2025-01-01"] * n,
        "reportDate": ["2024-12-31"] * n,
        "primaryDocument": ["doc.htm"] * n,
    }


@respx.mock
def test_older_filings_are_read_from_extra_pages_only_when_needed(client):
    # Like JPM: the recent list is all prospectus supplements plus one 10-K.
    respx.get(TICKERS_URL).respond(json=TICKERS)
    respx.get(SUBMISSIONS_URL.format(cik=320193)).respond(
        json={
            "filings": {
                "recent": _page(["424B2", "10-K", "424B2"], "recent"),
                "files": [{"name": "p1.json"}, {"name": "p2.json"}],
            }
        }
    )
    page1 = respx.get(SUBMISSIONS_PAGE_URL.format(name="p1.json")).respond(
        json=_page(["424B2", "10-K"], "p1")
    )
    page2 = respx.get(SUBMISSIONS_PAGE_URL.format(name="p2.json")).respond(
        json=_page(["10-K"], "p2")
    )

    assert [f.accession for f in client.list_filings("AAPL", "10-K", limit=1)] == ["recent-1"]
    assert page1.call_count == 0

    assert [f.accession for f in client.list_filings("AAPL", "10-K", limit=2)] == [
        "recent-1",
        "p1-1",
    ]
    assert page1.call_count == 1
    assert page2.call_count == 0
