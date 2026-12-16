from filings_qa.cli import DEFAULT_TICKERS, build_parser, main


def test_download_defaults():
    args = build_parser().parse_args(["download"])
    assert args.tickers == DEFAULT_TICKERS
    assert (args.annual, args.quarterly) == (2, 4)


def test_download_requires_user_agent(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setattr("filings_qa.cli.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert main(["download", "AAPL"]) == 1
    assert "SEC_USER_AGENT" in capsys.readouterr().err
