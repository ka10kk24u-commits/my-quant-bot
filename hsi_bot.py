"""Hang Seng Index (HSI) Stage 1 Quant Scanner + Stage 2 AI Research Committee."""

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

FALLBACK_HSI_TICKERS = [
    "0005.HK",
    "0388.HK",
    "0700.HK",
    "0939.HK",
    "0941.HK",
    "1299.HK",
    "2318.HK",
    "3690.HK",
    "9988.HK",
]


def get_hsi_tickers() -> list[str]:
    """Fetch Hang Seng Index constituent tickers with safe fallback list."""
    url = "https://en.wikipedia.org/wiki/Hang_Seng_Index"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=20)
        tables = pd.read_html(io.StringIO(response.text))
        for table in tables:
            if "Ticker" in table.columns or "Code" in table.columns:
                col = "Ticker" if "Ticker" in table.columns else "Code"
                tickers = table[col].astype(str).str.extract(r"(\d+)")[0].dropna().str.zfill(4) + ".HK"
                if len(tickers) > 0:
                    return tickers.tolist()
    except Exception as exc:
        print(redact_log(f"[HSI] Fallback list used ({type(exc).__name__})"))
        return list(FALLBACK_HSI_TICKERS)
    return list(FALLBACK_HSI_TICKERS)


def run_hsi_scanner(dry_run: bool = False, max_tickers: int = 0) -> str:
    """Scan HSI setups and evaluate top candidates via AI committee."""
    tickers = get_hsi_tickers()
    if not tickers:
        return ""
    if max_tickers > 0:
        tickers = tickers[:max_tickers]

    print(f"[HSI] Scanning {len(tickers)} constituents...")
    setups = []
    for symbol in tickers:
        try:
            time.sleep(0.12)
            df = yf.Ticker(symbol).history(period="1y")
            setup = compute_stage1_setup(symbol, "HK", "HKD", df)
            if setup is not None:
                setups.append(setup)
        except Exception:
            continue

    evaluated = run_committee_batch(setups)
    ai_cnt = sum(1 for _, v in evaluated if v is not None)
    buys = sum(1 for _, v in evaluated if v and v.verdict == "BUY")
    watches = sum(1 for _, v in evaluated if v and v.verdict == "WATCH")
    rejects = sum(1 for _, v in evaluated if v and v.verdict == "REJECT")
    print(f"[HSI] Stage 1 hits: {len(setups)} | AI evaluated: {ai_cnt} (BUY:{buys} WATCH:{watches} REJECT:{rejects})")

    date_str = time.strftime("%Y-%m-%d")
    report = format_committee_report(
        "🏮 恆指 (HSI) 雙階段 AI 投資委員會戰報",
        date_str,
        evaluated,
        "❌ 今日港股無符合條件標的。",
    )
    if dry_run:
        print(report)
    else:
        if evaluated:
            added = append_signals(date_str, "HK", evaluated)
            print(f"[HSI] Appended {added} record(s) to signal ledger.")
        send_telegram_report(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI Quant + AI Committee Scanner")
    parser.add_argument("--dry-run", action="store_true", help="Print report locally without sending Telegram")
    parser.add_argument("--limit", type=int, default=0, help="Optional max ticker count for quick dry runs")
    args = parser.parse_args()
    run_hsi_scanner(dry_run=args.dry_run, max_tickers=args.limit)
