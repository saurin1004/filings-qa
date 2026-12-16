# filings-qa spec

## Problem

Answering questions about a public company ("How much did Apple spend on R&D in
fiscal 2024?", "What supply-chain risks does Tesla list?") means digging through
10-K and 10-Q filings that run 100+ pages each. Generic chat-with-PDF tools
hallucinate numbers and rarely say where an answer came from.

Goal: a question-answering system over SEC filings that

- answers with citations to the exact filing section it used,
- says "not found in the filings" instead of guessing,
- is measured against a hand-checked eval set, so every change has a number attached.

## Scope (v1)

- Companies: ~10 large-cap US companies across sectors (AAPL, MSFT, JPM, TSLA,
  JNJ, XOM, AMZN, NVDA, PFE, WMT).
- Filings: latest 2 annual reports (10-K) and latest 4 quarterly reports (10-Q).
- Source: SEC EDGAR public APIs only.

Out of scope for v1: XBRL financial tables, earnings call transcripts, multi-company
comparison questions.

## Components

1. **Ingest** – download filings from EDGAR, respecting SEC fair-access rules
   (declared User-Agent, <= 10 requests/second), cache to disk.
2. **Parse** – strip HTML to clean text, keep section structure (Item 1A Risk
   Factors, Item 7 MD&A, ...).
3. **Chunk** – compare fixed-size, section-aware, and recursive chunking.
4. **Index** – dense embeddings (local model) + BM25, stored locally.
5. **Retrieve** – hybrid search with reciprocal rank fusion, then a cross-encoder reranker.
6. **Generate** – LLM answer constrained to retrieved context, with citations and
   abstention.
7. **Evaluate** – 100+ question set, metrics: retrieval recall@k, MRR, answer
   correctness, citation accuracy, abstention accuracy, latency, cost per query.
8. **Serve** – FastAPI endpoint + CLI.

## Evaluation plan

Each retrieval/generation change is run against the same eval set and recorded in
`results/`. The README reports the progression (baseline -> hybrid -> reranker ->
section-aware chunking) with numbers.

Question types in the eval set:

- numeric lookup ("What was total revenue in FY2024?")
- qualitative ("What risks related to China does the company describe?")
- unanswerable (answer is not in any filing; the system should abstain)

## Non-goals

- Investment advice. The system only reports what the filings say.

## Parser notes (from testing on real filings)

- Apple-style filings put each Item's full text under its heading, so every
  section is labeled.
- JPMorgan-style filings put short "refer to page N" stubs under each Item and
  attach the full annual/quarterly report (MD&A, financial statements, notes)
  without Item headings. In the 10-K that report sits after Item 15. In the 10-Q
  it comes right after the table of contents and is labeled `Unlabeled`.
  Item-level labels are too coarse for these filings, so the chunker also needs
  to record the nearest sub-heading for citations.
