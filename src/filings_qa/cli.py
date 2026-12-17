from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from filings_qa.edgar import EdgarClient
from filings_qa.evalset import load_questions, validate

DEFAULT_TICKERS = ["AAPL", "MSFT", "JPM", "TSLA", "JNJ", "XOM", "AMZN", "NVDA", "PFE", "WMT"]
RAW_DIR = Path("data/raw")
QUESTIONS = Path("eval/questions.jsonl")
INDEX_DIR = Path("data/index")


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


def cmd_check_evalset(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    problems = validate(questions, args.raw)
    for problem in problems:
        print(problem)
    by_type: dict[str, int] = {}
    for q in questions:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    verified = sum(q.verified for q in questions)
    counts = ", ".join(f"{n} {t}" for t, n in sorted(by_type.items()))
    print(f"{len(questions)} questions ({counts}); {verified} verified; {len(problems)} problems")
    return 1 if problems else 0


def cmd_index(args: argparse.Namespace) -> int:
    import time

    from filings_qa.dense import FastEmbedder
    from filings_qa.index import build, chunk_corpus

    embedder = FastEmbedder()
    for strategy in args.strategies:
        started = time.perf_counter()
        chunks = chunk_corpus(args.raw, strategy)
        build(chunks, args.out / strategy, embedder)
        elapsed = time.perf_counter() - started
        print(f"{strategy:10} {len(chunks):5} chunks  {elapsed:6.1f}s  -> {args.out / strategy}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from filings_qa.dense import FastEmbedder
    from filings_qa.index import Searcher

    searcher = Searcher.load(args.index / args.strategy, FastEmbedder())
    for rank, (chunk, score) in enumerate(searcher.search(args.query, args.method, args.k), 1):
        preview = " ".join(chunk.text.split())[:160]
        print(f"{rank}. [{score:.3f}] {chunk.citation}\n   {preview}")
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

    ev = sub.add_parser("check-evalset", help="check eval questions against the filings")
    ev.add_argument("--questions", type=Path, default=QUESTIONS)
    ev.add_argument("--raw", type=Path, default=RAW_DIR)
    ev.set_defaults(func=cmd_check_evalset)

    ix = sub.add_parser("index", help="chunk filings and build BM25 + embedding indexes")
    ix.add_argument(
        "--strategies",
        nargs="+",
        choices=["fixed", "section", "subheading"],
        default=["fixed", "section", "subheading"],
    )
    ix.add_argument("--raw", type=Path, default=RAW_DIR)
    ix.add_argument("--out", type=Path, default=INDEX_DIR)
    ix.set_defaults(func=cmd_index)

    se = sub.add_parser("search", help="query an index (for inspection)")
    se.add_argument("query")
    se.add_argument("--method", choices=["bm25", "dense"], default="bm25")
    se.add_argument("--strategy", choices=["fixed", "section", "subheading"], default="subheading")
    se.add_argument("-k", type=int, default=5)
    se.add_argument("--index", type=Path, default=INDEX_DIR)
    se.set_defaults(func=cmd_search)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Look for .env from the working directory, not from this module's location.
    load_dotenv(find_dotenv(usecwd=True))
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
