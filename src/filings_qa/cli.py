from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from filings_qa.edgar import EdgarClient

DEFAULT_TICKERS = ["AAPL", "MSFT", "JPM", "TSLA", "JNJ", "XOM", "AMZN", "NVDA", "PFE", "WMT"]
RAW_DIR = Path("data/raw")


def cmd_download(args: argparse.Namespace) -> int:
    user_agent = os.environ.get("SEC_USER_AGENT", "")
    if not user_agent:
        print("SEC_USER_AGENT is not set (see .env.example)", file=sys.stderr)
        return 1

    client = EdgarClient(user_agent, cache_dir=args.out)
    wanted = {"10-K": args.annual, "10-Q": args.quarterly}
    for ticker in args.tickers:
        for form, limit in wanted.items():
            for filing in client.list_filings(ticker, form, limit):
                path = client.download(filing)
                print(f"{ticker:5} {form:5} {filing.report_date}  {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filings-qa")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="download filings from EDGAR")
    dl.add_argument("tickers", nargs="*", default=DEFAULT_TICKERS)
    dl.add_argument("--annual", type=int, default=2, help="number of 10-Ks per company")
    dl.add_argument("--quarterly", type=int, default=4, help="number of 10-Qs per company")
    dl.add_argument("--out", type=Path, default=RAW_DIR)
    dl.set_defaults(func=cmd_download)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Look for .env from the working directory, not from this module's location.
    load_dotenv(find_dotenv(usecwd=True))
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
