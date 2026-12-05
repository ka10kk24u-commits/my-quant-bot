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


def get_hsi_tickers() -> list[str]:
    url = "https://en.wikipedia.org/wiki/Hang_Seng_Index"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=20)
        tables = pd.read_html(io.StringIO(response.text))
        for table in tables:
            if "Ticker" in table.columns or "Code" in table.columns:
                col = "Ticker" if "Ticker" in table.columns else "Code"
                tickers = table[col].astype(str).str.zfill(4) + ".HK"
                return tickers.tolist()
    except Exception as e:
        print(redact_log(f"[HSI] Fallback list used ({type(e).__name__})"))
        return ["0005.HK", "0388.HK", "0700.HK", "0939.HK", "0941.HK", "1299.HK", "2318.HK", "3690.HK", "9988.HK"]
    return ["0005.HK", "0388.HK", "0700.HK", "0939.HK", "0941.HK", "1299.HK", "2318.HK", "3690.HK", "9988.HK"]


def run_hsi_scanner() -> None:
    tickers = get_hsi_tickers()
    if not tickers:
        return

    print(f"[HSI] Scanning {len(tickers)} constituents...")
    passed_stocks = []

    for symbol in tickers:
        try:
            time.sleep(0.15)
            df = yf.Ticker(symbol).history(period="1y")
            if len(df) < 200:
                continue

            df["SMA_200"] = ta.sma(df["Close"], length=200)
            df["RSI_14"] = ta.rsi(df["Close"], length=14)

            latest = df.iloc[-1]
            price = round(latest["Close"], 2)
            sma = round(latest["SMA_200"], 2)
            rsi = round(latest["RSI_14"], 2)

            if price > sma and rsi <= 30:
                stop_loss = round(price * 0.92, 2)
                passed_stocks.append(
                    f"🏮 <b>{symbol}</b>\n"
                    f"💵 現價: ${price:.2f}\n"
                    f"🛡️ 停損: ${stop_loss:.2f}\n"
                    f"📊 RSI: {rsi:.2f}"
                )
        except Exception:
            continue

    report = "<b>🏮 恆指成分股 (HS50+) 掃描報告</b>\n"
    report += f"📅 日期: {time.strftime('%Y-%m-%d')}\n--------------------\n"
    report += "\n\n".join(passed_stocks) if passed_stocks else "❌ 今日港股無符合條件標的。"

    send_telegram_message(report)


if __name__ == "__main__":
    run_hsi_scanner()