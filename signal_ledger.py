"""Persistent historical signal ledger and post-trade evaluation utilities."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from ai_committee import CommitteeVerdict, StockSetup

DEFAULT_LEDGER_PATH = os.path.join(os.path.dirname(__file__), "data", "signal_ledger.jsonl")


def load_ledger(ledger_path: str = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Load JSONL records safely from disk, skipping malformed lines."""
    if not ledger_path or not os.path.exists(ledger_path):
        return []
    records: list[dict[str, Any]] = []
    with open(ledger_path, "r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("symbol"):
                records.append(obj)
    return records


def append_signals(
    date_str: str,
    market: str,
    evaluated: list[tuple["StockSetup", Optional["CommitteeVerdict"]]],
    ledger_path: str = DEFAULT_LEDGER_PATH,
) -> int:
    """Append deduplicated Stage 1 + Stage 2 verdicts to JSONL ledger."""
    if not evaluated:
        return 0
    parent = os.path.dirname(os.path.abspath(ledger_path))
    os.makedirs(parent, exist_ok=True)

    existing = load_ledger(ledger_path)
    seen_keys = {
        (str(r.get("date", "")), str(r.get("market", "")), str(r.get("symbol", "")))
        for r in existing
    }

    added = 0
    with open(ledger_path, "a", encoding="utf-8") as fh:
        for setup, verdict in evaluated:
            key = (str(date_str), str(market), str(setup.symbol))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            rec = {
                "date": str(date_str),
                "market": str(market),
                "symbol": str(setup.symbol),
                "currency": str(setup.currency),
                "entry_price": round(float(setup.price), 4),
                "stop_loss": round(float(setup.stop_loss), 4),
                "rsi14": round(float(setup.rsi14), 2),
                "verdict": verdict.verdict if verdict else "QUANT_ONLY",
                "conviction": int(verdict.conviction) if verdict else 0,
                "position_size_pct": round(float(verdict.position_size_pct), 2) if verdict else 0.0,
                "catalyst_summary": str(verdict.catalyst_summary) if verdict else "",
                "model": str(verdict.model_used) if verdict else "quant_only",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
    return added


def evaluate_ledger_performance(
    records: list[dict[str, Any]],
    price_lookup_fn: Callable[[str], Optional[float]],
) -> dict[str, dict[str, float]]:
    """Compare realized price returns across BUY / WATCH / REJECT / QUANT_ONLY verdicts."""
    buckets: dict[str, dict[str, Any]] = {}
    price_cache: dict[str, Optional[float]] = {}

    for rec in records:
        symbol = str(rec.get("symbol", "")).strip()
        if not symbol:
            continue
        entry = float(rec.get("entry_price") or 0.0)
        if entry <= 0.0:
            continue
        if symbol not in price_cache:
            try:
                price_cache[symbol] = price_lookup_fn(symbol)
            except Exception:
                price_cache[symbol] = None
        cur = price_cache[symbol]
        if cur is None or float(cur) <= 0.0:
            continue

        cur_val = float(cur)
        stop_loss = float(rec.get("stop_loss") or 0.0)
        ret_pct = ((cur_val - entry) / entry) * 100.0
        verdict = str(rec.get("verdict") or "QUANT_ONLY").upper()
        bucket = buckets.setdefault(verdict, {"count": 0, "wins": 0, "stop_hits": 0, "ret_sum": 0.0})
        bucket["count"] += 1
        if ret_pct > 0.0:
            bucket["wins"] += 1
        if stop_loss > 0.0 and cur_val <= stop_loss:
            bucket["stop_hits"] += 1
        bucket["ret_sum"] += ret_pct

    summary: dict[str, dict[str, float]] = {}
    for verdict, b in buckets.items():
        cnt = int(b["count"])
        summary[verdict] = {
            "count": cnt,
            "wins": int(b["wins"]),
            "win_rate_pct": round((b["wins"] / cnt) * 100.0, 1) if cnt > 0 else 0.0,
            "avg_ret_pct": round(b["ret_sum"] / cnt, 2) if cnt > 0 else 0.0,
            "stop_hits": int(b["stop_hits"]),
        }
    return summary


def format_ledger_summary(perf: dict[str, dict[str, float]]) -> str:
    """Format Traditional Chinese HTML summary comparing AI BUY vs REJECT performance."""
    if not perf:
        return "📒 <b>AI 歷史訊號帳本</b>：尚無可評比之歷史紀錄。"
    lines = ["📒 <b>AI 歷史訊號勝率檢核</b>"]
    labels = {"BUY": "🟢 BUY", "WATCH": "🟡 WATCH", "REJECT": "🔴 REJECT", "QUANT_ONLY": "📌 QUANT_ONLY"}
    for key in ("BUY", "WATCH", "REJECT", "QUANT_ONLY"):
        st = perf.get(key)
        if not st or st.get("count", 0) <= 0:
            continue
        lines.append(
            f"{labels[key]} ({int(st['count'])}筆): 勝率 {st['win_rate_pct']:.1f}% | "
            f"平均報酬 {st['avg_ret_pct']:+.2f}% | 觸及停損 {int(st['stop_hits'])}次"
        )
    return "\n".join(lines)
