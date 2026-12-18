"""Stage 2 Multi-Agent AI Research Committee & Shared Quant Utilities.

Pipeline:
1. Agent 1 (Catalyst & News Grounding): Gemini + Google Search Grounding (14-day catalysts/earnings).
2. Agent 2 (Bear / Devil's Advocate): Identifies value traps, guidance cuts, dilution, or macro risks.
3. Agent 3 (Chief Risk & Sizing Judge): Gemini Structured Outputs (responseSchema) -> BUY/WATCH/REJECT.

Gracefully falls back to pure quant mode when GEMINI_API_KEY is unset or upstream fails.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import os
import re
from typing import Any, Callable, Optional
import pandas as pd
import requests

try:
    import pandas_ta as ta  # type: ignore
except ImportError:
    ta = None

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODELS = ("gemini-2.5-flash", "gemini-2.5-pro")
TELEGRAM_MSG_LIMIT = 3900

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "verdict": {"type": "STRING", "enum": ["BUY", "WATCH", "REJECT"]},
        "conviction": {"type": "INTEGER"},
        "position_size_pct": {"type": "NUMBER"},
        "catalyst_summary": {"type": "STRING"},
        "bear_risk": {"type": "STRING"},
        "action_plan": {"type": "STRING"},
    },
    "required": [
        "verdict",
        "conviction",
        "position_size_pct",
        "catalyst_summary",
        "bear_risk",
        "action_plan",
    ],
}


@dataclass(frozen=True)
class StockSetup:
    """Quantitative technical snapshot from Stage 1 screener."""

    symbol: str
    market: str
    currency: str
    price: float
    sma200: float
    dist_sma200_pct: float
    rsi14: float
    atr14: float
    stop_loss: float
    vol_ratio: float
    ret_5d_pct: float
    drawdown_52w_pct: float


@dataclass(frozen=True)
class CommitteeVerdict:
    """Structured investment committee verdict for a quantitative setup."""

    verdict: str
    conviction: int
    position_size_pct: float
    catalyst_summary: str
    bear_risk: str
    action_plan: str
    model_used: str = ""
    grounded_sources: tuple[str, ...] = ()


def redact_log(msg: Any) -> str:
    """Mask Telegram and Gemini credentials in logs or error messages."""
    text = str(msg or "")
    for env_key in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID", "GEMINI_API_KEY"):
        val = os.getenv(env_key, "")
        if val and len(val) >= 4:
            text = text.replace(val, "***")
    text = re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", text)
    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "AIza***", text)


def _post_with_redacted_errors(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> Any:
    return requests.post(url, headers=headers, json=payload, timeout=timeout)


def _compute_rsi_wilder(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0)


def _compute_atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()


def compute_stage1_setup(symbol: str, market: str, currency: str, df: pd.DataFrame) -> Optional[StockSetup]:
    """Compute Stage 1 indicators and return StockSetup if Price > SMA200 and RSI14 <= 30."""
    if df is None or len(df) < 200:
        return None
    work = df.copy()
    if ta is not None:
        work["SMA_200"] = ta.sma(work["Close"], length=200)
        work["RSI_14"] = ta.rsi(work["Close"], length=14)
        if {"High", "Low", "Close"}.issubset(work.columns):
            work["ATR_14"] = ta.atr(work["High"], work["Low"], work["Close"], length=14)
        else:
            work["ATR_14"] = work["Close"] * 0.02
    else:
        work["SMA_200"] = work["Close"].rolling(window=200, min_periods=200).mean()
        work["RSI_14"] = _compute_rsi_wilder(work["Close"], length=14)
        if {"High", "Low", "Close"}.issubset(work.columns):
            work["ATR_14"] = _compute_atr_wilder(work["High"], work["Low"], work["Close"], length=14)
        else:
            work["ATR_14"] = work["Close"] * 0.02

    latest = work.iloc[-1]
    price = float(latest["Close"])
    sma200 = float(latest["SMA_200"]) if pd.notna(latest["SMA_200"]) else 0.0
    rsi14 = float(latest["RSI_14"]) if pd.notna(latest["RSI_14"]) else 100.0
    if sma200 <= 0 or not (price > sma200 and rsi14 <= 30.0):
        return None

    atr14 = float(latest["ATR_14"]) if pd.notna(latest["ATR_14"]) else round(price * 0.025, 4)
    stop_atr = price - 2.0 * atr14
    stop_pct = price * 0.92
    stop_loss = max(stop_atr, stop_pct) if stop_atr > 0 else stop_pct

    vol_ratio = 1.0
    if "Volume" in work.columns and len(work) >= 20:
        avg20 = float(work["Volume"].iloc[-20:].mean() or 0.0)
        cur_vol = float(latest["Volume"] or 0.0)
        if avg20 > 0:
            vol_ratio = cur_vol / avg20

    ret_5d_pct = 0.0
    if len(work) >= 6:
        prev5 = float(work["Close"].iloc[-6] or 0.0)
        if prev5 > 0:
            ret_5d_pct = ((price - prev5) / prev5) * 100.0

    high_window = work["High"] if "High" in work.columns else work["Close"]
    high_52w = float(high_window.iloc[-min(252, len(work)):].max() or price)
    drawdown_52w_pct = ((price - high_52w) / high_52w) * 100.0 if high_52w > 0 else 0.0

    return StockSetup(
        symbol=symbol,
        market=market,
        currency=currency,
        price=round(price, 2),
        sma200=round(sma200, 2),
        dist_sma200_pct=round(((price - sma200) / sma200) * 100.0, 2),
        rsi14=round(rsi14, 2),
        atr14=round(atr14, 2),
        stop_loss=round(stop_loss, 2),
        vol_ratio=round(vol_ratio, 2),
        ret_5d_pct=round(ret_5d_pct, 2),
        drawdown_52w_pct=round(drawdown_52w_pct, 2),
    )


def _extract_candidate_text(resp_json: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    cands = resp_json.get("candidates") or []
    if not cands:
        return "", ()
    first = cands[0] if isinstance(cands[0], dict) else {}
    parts = ((first.get("content") or {}).get("parts")) or []
    text = "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")).strip()

    sources: list[str] = []
    gm = first.get("groundingMetadata") or {}
    for ch in gm.get("groundingChunks") or []:
        web = ch.get("web") if isinstance(ch, dict) else None
        if isinstance(web, dict) and web.get("title"):
            sources.append(str(web["title"])[:60])
    return text, tuple(dict.fromkeys(sources))[:3]


def _call_gemini(
    api_key: str,
    prompt: str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    use_search: bool = False,
    response_schema: Optional[dict[str, Any]] = None,
    temperature: float = 0.2,
    timeout: int = 25,
    post_fn: Callable[..., Any] = _post_with_redacted_errors,
) -> tuple[str, str, tuple[str, ...]]:
    """Call Gemini REST API with header auth (never URL query key) and model fallback."""
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if use_search:
        body["tools"] = [{"google_search": {}}]
    if response_schema is not None:
        body["generationConfig"]["responseMimeType"] = "application/json"
        body["generationConfig"]["responseSchema"] = response_schema

    last_err = ""
    for model in models:
        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        try:
            resp = post_fn(url, headers, body, timeout)
            if resp.status_code == 200:
                text, sources = _extract_candidate_text(resp.json())
                if text:
                    return text, model, sources
                last_err = f"{model}:EMPTY"
                continue
            last_err = f"{model}:HTTP_{resp.status_code}"
            if resp.status_code in (400, 404, 429, 500, 503):
                continue
            break
        except Exception as exc:
            last_err = f"{model}:{type(exc).__name__}"
            continue
    raise RuntimeError(redact_log(last_err or "GEMINI_UNAVAILABLE"))


def _normalize_verdict(raw: dict[str, Any], model_used: str, sources: tuple[str, ...]) -> CommitteeVerdict:
    verdict = str(raw.get("verdict", "WATCH")).strip().upper()
    if verdict not in ("BUY", "WATCH", "REJECT"):
        verdict = "WATCH"
    try:
        conviction = int(round(float(raw.get("conviction", 5))))
    except (TypeError, ValueError):
        conviction = 5
    conviction = max(1, min(10, conviction))

    try:
        pos_pct = float(raw.get("position_size_pct", 0.0))
    except (TypeError, ValueError):
        pos_pct = 0.0
    pos_pct = 0.0 if verdict == "REJECT" else round(max(0.0, min(10.0, pos_pct)), 1)

    return CommitteeVerdict(
        verdict=verdict,
        conviction=conviction,
        position_size_pct=pos_pct,
        catalyst_summary=str(raw.get("catalyst_summary", "")).strip()[:180],
        bear_risk=str(raw.get("bear_risk", "")).strip()[:180],
        action_plan=str(raw.get("action_plan", "")).strip()[:140],
        model_used=model_used,
        grounded_sources=sources,
    )


def evaluate_setup_with_committee(
    setup: StockSetup,
    api_key: Optional[str] = None,
    *,
    models: Optional[tuple[str, ...]] = None,
    post_fn: Callable[..., Any] = _post_with_redacted_errors,
) -> Optional[CommitteeVerdict]:
    """Run 3-Agent AI Research Committee on one quantitative setup."""
    key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        return None

    env_model = os.getenv("GEMINI_MODEL", "").strip()
    model_chain = models or ((env_model,) + tuple(m for m in DEFAULT_MODELS if m != env_model) if env_model else DEFAULT_MODELS)
    quant_brief = (
        f"標的: {setup.symbol} ({setup.market}) | 現價: {setup.price:.2f} {setup.currency} | "
        f"200SMA: {setup.sma200:.2f} ({setup.dist_sma200_pct:+.2f}%) | "
        f"RSI(14): {setup.rsi14:.2f} | ATR(14): {setup.atr14:.2f} | "
        f"量比(20D): {setup.vol_ratio:.2f}x | 5日漲跌: {setup.ret_5d_pct:+.2f}% | "
        f"距52週高點: {setup.drawdown_52w_pct:+.2f}%"
    )

    try:
        # Agent 1: Catalyst & News Grounding Agent
        catalyst_prompt = (
            "你是機構股票催化劑研究員。請用 Google Search 查詢以下標的近 14 天內的最新新聞、"
            "財報、業績指引、大股東動向或產業事件，並以繁體中文 3 點內條列客觀事實（限 180 字內，無需寒暄）：\n"
            + quant_brief
        )
        catalyst_notes, _, sources = _call_gemini(
            key, catalyst_prompt, models=model_chain, use_search=True, temperature=0.1, post_fn=post_fn
        )

        # Agent 2: Bear / Devil's Advocate Agent
        bear_prompt = (
            "你是對沖基金空頭風控辯手 (Devil's Advocate)。請根據以下量化訊號與近況搜尋摘要，"
            "專注揭露為什麼這次 RSI<=30 可能是接飛刀／價值陷阱（如財報惡化、監管、估值泡沫、放量下殺或大盤逆風）。"
            "請以繁體中文 3 點內精準指出最大下行風險（限 180 字內）：\n"
            f"[量化快照]\n{quant_brief}\n\n[催化與新聞]\n{catalyst_notes}"
        )
        bear_notes, _, _ = _call_gemini(
            key, bear_prompt, models=model_chain, use_search=False, temperature=0.2, post_fn=post_fn
        )

        # Agent 3: Chief Risk & Sizing Judge (Structured Outputs)
        judge_prompt = (
            "你是首席投資委員會風控裁判。請綜合量化指標、多頭催化劑與空頭風險反駁，作出紀律裁決：\n"
            "- BUY: 基本面無重大地雷且為優質趨勢回踩，conviction >= 7，建議單筆風險倉位 2~8%。\n"
            "- WATCH: 訊號中性或待財報／關鍵支撐確認，conviction 4~6，建議試單/觀察 0~2%。\n"
            "- REJECT: 存在明顯基本面惡化、價值陷阱或不可控二元事件，position_size_pct 必須為 0。\n"
            "所有文字欄位使用精簡繁體中文。\n\n"
            f"[量化快照]\n{quant_brief}\n\n[Agent 1 催化事實]\n{catalyst_notes}\n\n[Agent 2 空頭風險]\n{bear_notes}"
        )
        raw_json_str, used_model, _ = _call_gemini(
            key,
            judge_prompt,
            models=model_chain,
            use_search=False,
            response_schema=VERDICT_SCHEMA,
            temperature=0.0,
            post_fn=post_fn,
        )
        parsed = json.loads(raw_json_str)
        return _normalize_verdict(parsed if isinstance(parsed, dict) else {}, used_model, sources)
    except Exception as exc:
        print(redact_log(f"[AI Committee] {setup.symbol} degraded to Quant-Only ({exc})"))
        return None


def run_committee_batch(
    setups: list[StockSetup],
    api_key: Optional[str] = None,
    *,
    max_candidates: Optional[int] = None,
    post_fn: Callable[..., Any] = _post_with_redacted_errors,
) -> list[tuple[StockSetup, Optional[CommitteeVerdict]]]:
    """Sort oversold setups by lowest RSI and run Stage 2 AI committee on top candidates."""
    ordered = sorted(setups, key=lambda s: s.rsi14)
    limit = max_candidates if max_candidates is not None else int(os.getenv("MAX_AI_CANDIDATES", "5") or "5")
    key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()

    results: list[tuple[StockSetup, Optional[CommitteeVerdict]]] = []
    for idx, setup in enumerate(ordered):
        verdict = evaluate_setup_with_committee(setup, key, post_fn=post_fn) if (key and idx < max(0, limit)) else None
        results.append((setup, verdict))
    return results


def _format_single_card(setup: StockSetup, verdict: Optional[CommitteeVerdict]) -> str:
    sym = html.escape(setup.symbol)
    cur_sym = "HK$" if setup.currency == "HKD" else "$"
    quant_line = (
        f"💵 現價: {cur_sym}{setup.price:.2f} (SMA200 {setup.dist_sma200_pct:+.1f}%) | "
        f"🛡️ 停損: {cur_sym}{setup.stop_loss:.2f}\n"
        f"📊 RSI: {setup.rsi14:.2f} | 量比: {setup.vol_ratio:.2f}x | 5D: {setup.ret_5d_pct:+.1f}%"
    )
    if verdict is None:
        return f"📌 <b>{sym}</b> <i>[純量化模式]</i>\n{quant_line}"

    badge_map = {"BUY": "🟢 BUY", "WATCH": "🟡 WATCH", "REJECT": "🔴 REJECT"}
    badge = badge_map.get(verdict.verdict, verdict.verdict)
    lines = [
        f"<b>{badge} | {sym}</b> (信心 {verdict.conviction}/10 | 建議倉位 {verdict.position_size_pct:.1f}%)",
        quant_line,
        f"⚡ 催化: {html.escape(verdict.catalyst_summary)}",
        f"⚠️ 風險: {html.escape(verdict.bear_risk)}",
        f"🎯 行動: {html.escape(verdict.action_plan)}",
    ]
    return "\n".join(lines)


def format_committee_report(
    title: str,
    date_str: str,
    evaluated: list[tuple[StockSetup, Optional[CommitteeVerdict]]],
    empty_text: str,
) -> str:
    """Format Stage 1 + Stage 2 report ordered by BUY -> WATCH -> Quant-Only -> REJECT."""
    header = f"<b>{html.escape(title)}</b>\n📅 日期: {html.escape(date_str)}\n--------------------"
    if not evaluated:
        return f"{header}\n{html.escape(empty_text)}"

    priority = {"BUY": 0, "WATCH": 1, None: 2, "REJECT": 3}
    ranked = sorted(
        evaluated,
        key=lambda item: (priority.get(item[1].verdict if item[1] else None, 2), -(item[1].conviction if item[1] else 0), item[0].rsi14),
    )

    ai_active = sum(1 for _, v in ranked if v is not None)
    buys = sum(1 for _, v in ranked if v and v.verdict == "BUY")
    watches = sum(1 for _, v in ranked if v and v.verdict == "WATCH")
    rejects = sum(1 for _, v in ranked if v and v.verdict == "REJECT")
    summary = (
        f"🏛️ Stage 1 候選: {len(ranked)} 檔 | Stage 2 AI 複審: {ai_active} 檔 "
        f"(🟢BUY:{buys} 🟡WATCH:{watches} 🔴REJECT:{rejects})"
    )
    cards = [_format_single_card(s, v) for s, v in ranked]
    return "\n\n".join([header + "\n" + summary] + cards)


def chunk_telegram_message(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """Split long HTML reports along paragraph boundaries without breaking tags."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur = ""
    for para in text.split("\n\n"):
        if len(para) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(para), limit):
                chunks.append(para[i : i + limit])
            continue
        cand = f"{cur}\n\n{para}" if cur else para
        if len(cand) <= limit:
            cur = cand
        else:
            chunks.append(cur)
            cur = para
    if cur:
        chunks.append(cur)
    return chunks


def send_telegram_report(message: str) -> bool:
    """Send report safely via Telegram Bot API with chunking and secret redaction."""
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Notify] Credentials not configured; skipping send.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = chunk_telegram_message(message)
    all_ok = True
    for part in chunks:
        payload = {"chat_id": chat_id, "text": part, "parse_mode": "HTML"}
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if resp.status_code != 200:
                print(redact_log(f"[Notify] HTTP {resp.status_code}"))
                all_ok = False
        except Exception as exc:
            print(redact_log(f"[Notify] Error: {type(exc).__name__}"))
            all_ok = False
    if all_ok and chunks:
        print(redact_log(f"[Notify] Sent {len(chunks)} chunk(s) to Telegram (HTTP 200)"))
    return all_ok
