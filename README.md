# my-quant-bot (Stage 1 Quant Screener + Stage 2 AI Research Committee)

雙階段自動化港股（HSI）與美股（S&P 500）趨勢回踩掃描器：

1. **Stage 1（技術面量化初篩）**：`Close > SMA_200` 且 `RSI_14 <= 30`，同步計算 `ATR_14` 動態停損、20 日均量比、5 日漲跌幅與 52 週回撤。
2. **Stage 2（三角色 AI 投資研究委員會，選配 `GEMINI_API_KEY`）**：
   - **Agent 1 (Catalyst & News Grounding)**：使用 Gemini + Google Search Grounding 檢索近 14 日財報、指引與產業新聞。
   - **Agent 2 (Bear / Devil's Advocate)**：專責找出價值陷阱、指引下修或接飛刀風險。
   - **Agent 3 (Chief Risk & Sizing Judge)**：透過 Gemini **Structured Outputs (`responseSchema`)** 輸出確定性裁決（`BUY` / `WATCH` / `REJECT`、信心 `1–10`、建議倉位 `%`）。

## GitHub Actions Secrets 設定
- `TELEGRAM_TOKEN`（必填：Telegram Bot Token）
- `TELEGRAM_CHAT_ID`（必填：Telegram Chat ID）
- `GEMINI_API_KEY`（建議設定：Gemini API Key；未設定時自動降級為純量化模式，不影響排程）

## 可觀測性與歷史訊號勝率帳本 (`signal_ledger.py`)
- **掃描執行摘要**：`hsi_bot.py` / `bot.py` 每次執行均於 Actions 日誌印出 `Stage 1 hits | AI evaluated (BUY / WATCH / REJECT)` 與 `[Notify] Sent N chunk(s) to Telegram (HTTP 200)`（全數遮罩敏感憑證）。
- **歷史帳本與勝率檢核**：實戰訊號以同日去重格式寫入 `data/signal_ledger.jsonl`（由 GitHub Actions `signal-ledger` Artifact 保存 90 天），並支援透過 `evaluate_ledger_performance` / `format_ledger_summary` 比較 AI `BUY` 與 `REJECT` 後續報酬與停損觸發率。

## 本機測試與乾跑
```powershell
python -m unittest discover -v
python hsi_bot.py --dry-run
python bot.py --dry-run
```
