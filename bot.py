import io
import os
import re
import time
import warnings
import requests
import pandas as pd
import pandas_ta as ta
import yfinance as yf

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

warnings.filterwarnings("ignore")


def redact_log(msg) -> str:
    s = str(msg or "")
    for secret in (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID):
        if secret and len(secret) >= 4:
            s = s.replace(secret, "***")
    return re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", s)


def send_telegram_message(message: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Notify] Credentials not configured; skipping send.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code != 200:
            print(f"[Notify] HTTP {r.status_code}")
    except Exception as e:
        print(f"[Notify] Error: {type(e).__name__}")


def run_quant_scanner() -> None:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=20)
        sp500_table = pd.read_html(io.StringIO(response.text))[0]
        tickers = sp500_table["Symbol"].str.replace(".", "-", regex=False).tolist()
    except Exception as e:
        print(redact_log(f"[S&P500] List fetch failed: {type(e).__name__}"))
        return

    passed_stocks = []
    for symbol in tickers:
        try:
            time.sleep(0.1)
            df = yf.Ticker(symbol).history(period="1y")
            if len(df) < 200:
                continue
            df["SMA_200"] = ta.sma(df["Close"], length=200)
            df["RSI_14"] = ta.rsi(df["Close"], length=14)
            latest = df.iloc[-1]
            if latest["Close"] > latest["SMA_200"] and latest["RSI_14"] <= 30:
                passed_stocks.append(
                    f"📌 <b>{symbol}</b>\n"
                    f"💵 現價: ${latest['Close']:.2f}\n"
                    f"🛡️ 停損: ${latest['Close']*0.92:.2f}\n"
                    f"📊 RSI: {latest['RSI_14']:.2f}"
                )
        except Exception:
            continue

    report = "<b>🤖 S&P 500 自動雷達報告</b>\n--------------------\n"
    report += "\n\n".join(passed_stocks) if passed_stocks else "❌ 今日無符合超賣條件獵物。"
    send_telegram_message(report)


if __name__ == "__main__":
    run_quant_scanner()