"""S&P 500 Stage 1 Quant Scanner + Stage 2 AI Research Committee."""

import argparse
import io
import time
import warnings
import pandas as pd
import requests

try:
    import yfinance as yf  # type: ignore
except ImportError:
    yf = None

from ai_committee import (
    compute_stage1_setup,
    format_committee_report,
    redact_log,
    run_committee_batch,
    send_telegram_report,
)
from signal_ledger import append_signals

warnings.filterwarnings("ignore")


def get_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 constituent symbols from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=20)
        sp500_table = pd.read_html(io.StringIO(response.text))[0]
        return sp500_table["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
    except Exception as exc:
        print(redact_log(f"[S&P500] List fetch failed: {type(exc).__name__}"))
        return []


def run_quant_scanner(dry_run: bool = False, max_tickers: int = 0) -> str:
    """Scan S&P 500 setups and evaluate top candidates via AI committee."""
    tickers = get_sp500_tickers()
    if not tickers:
        return ""
    if max_tickers > 0:
        tickers = tickers[:max_tickers]

    print(f"[S&P500] Scanning {len(tickers)} constituents...")
    setups = []
    for symbol in tickers:
        try:
            time.sleep(0.08)
            df = yf.Ticker(symbol).history(period="1y")
            setup = compute_stage1_setup(symbol, "US", "USD", df)
            if setup is not None:
                setups.append(setup)
        except Exception:
            continue

    evaluated = run_committee_batch(setups)
    ai_cnt = sum(1 for _, v in evaluated if v is not None)
    buys = sum(1 for _, v in evaluated if v and v.verdict == "BUY")
    watches = sum(1 for _, v in evaluated if v and v.verdict == "WATCH")
    rejects = sum(1 for _, v in evaluated if v and v.verdict == "REJECT")
    print(f"[S&P500] Stage 1 hits: {len(setups)} | AI evaluated: {ai_cnt} (BUY:{buys} WATCH:{watches} REJECT:{rejects})")

    date_str = time.strftime("%Y-%m-%d")
    report = format_committee_report(
        "🤖 S&P 500 雙階段 AI 投資委員會戰報",
        date_str,
        evaluated,
        "❌ 今日無符合超賣條件標的。",
    )
    if dry_run:
        print(report)
    else:
        if evaluated:
            added = append_signals(date_str, "US", evaluated)
            print(f"[S&P500] Appended {added} record(s) to signal ledger.")
        send_telegram_report(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S&P 500 Quant + AI Committee Scanner")
    parser.add_argument("--dry-run", action="store_true", help="Print report locally without sending Telegram")
    parser.add_argument("--limit", type=int, default=0, help="Optional max ticker count for quick dry runs")
    args = parser.parse_args()
    run_quant_scanner(dry_run=args.dry_run, max_tickers=args.limit)
