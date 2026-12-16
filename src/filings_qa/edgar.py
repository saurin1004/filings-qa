"""Download 10-K / 10-Q filings from SEC EDGAR.

SEC fair-access rules: declare a User-Agent with contact info and stay under
10 requests per second. Downloaded documents are cached on disk so re-runs
don't hit EDGAR again.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    form: str
    accession: str
    filing_date: str
    report_date: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik,
            accession=self.accession.replace("-", ""),
            document=self.primary_document,
        )

    @property
    def filename(self) -> str:
        return f"{self.form}_{self.report_date}_{self.accession}.htm"


class EdgarClient:
    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        min_interval: float = 0.12,
        client: httpx.Client | None = None,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError("SEC requires a User-Agent with contact email, e.g. 'Name me@x.com'")
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval
        self._last_request = 0.0
        self._http = client or httpx.Client(timeout=30.0, follow_redirects=True)
        self._http.headers["User-Agent"] = user_agent
        self._cik_by_ticker: dict[str, int] | None = None

    def _get(self, url: str) -> httpx.Response:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()
        resp = self._http.get(url)
        resp.raise_for_status()
        return resp

    def cik_for(self, ticker: str) -> int:
        if self._cik_by_ticker is None:
            data = self._get(TICKERS_URL).json()
            self._cik_by_ticker = {
                row["ticker"].upper(): int(row["cik_str"]) for row in data.values()
            }
        try:
            return self._cik_by_ticker[ticker.upper()]
        except KeyError:
            raise ValueError(f"unknown ticker: {ticker}") from None

    def list_filings(self, ticker: str, form: str, limit: int) -> list[Filing]:
        """Most recent `limit` filings of one form type, newest first."""
        if limit <= 0:
            return []
        cik = self.cik_for(ticker)
        filings = []
        for page in self._submission_pages(cik):
            for i, f in enumerate(page["form"]):
                if f != form:  # skips amendments like 10-K/A on purpose
                    continue
                filings.append(
                    Filing(
                        ticker=ticker.upper(),
                        cik=cik,
                        form=f,
                        accession=page["accessionNumber"][i],
                        filing_date=page["filingDate"][i],
                        report_date=page["reportDate"][i],
                        primary_document=page["primaryDocument"][i],
                    )
                )
                if len(filings) == limit:
                    return filings
        return filings

    def _submission_pages(self, cik: int) -> Iterator[dict]:
        """Yield filing-history pages, newest first.

        The main submissions file only covers about the last year. Big
        issuers (JPM files ~2,000 prospectus supplements a month) push their
        older 10-Ks into the extra pages listed under filings.files, which are
        fetched only if needed.
        """
        data = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        yield data["filings"]["recent"]
        for extra in data["filings"].get("files", []):
            yield self._get(SUBMISSIONS_PAGE_URL.format(name=extra["name"])).json()

    def download(self, filing: Filing) -> Path:
        """Save the filing's primary document plus a metadata sidecar. Cached."""
        out_dir = self.cache_dir / filing.ticker
        path = out_dir / filing.filename
        if path.exists():
            return path
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._get(filing.url).content)
        path.with_suffix(".json").write_text(json.dumps(asdict(filing), indent=2))
        return path
