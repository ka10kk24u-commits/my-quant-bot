"""Unit tests for Stage 1 indicators, Stage 2 AI Committee, and scanner integration."""

import json
import os
import unittest
from unittest.mock import patch
import pandas as pd

import ai_committee
import bot
import hsi_bot


class _FakeResponse:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body

    def json(self) -> dict:
        return self._body


def _make_oversold_uptrend_df(days: int = 230) -> pd.DataFrame:
    # Steady uptrend from 100 -> 150, then sharp 10-day pullback remaining > SMA200
    closes = [100.0 + i * 0.25 for i in range(days - 10)]
    peak = closes[-1]
    for k in range(1, 11):
        closes.append(peak - k * 2.1)
    highs = [c * 1.015 for c in closes]
    lows = [c * 0.985 for c in closes]
    vols = [1_000_000.0] * (days - 1) + [1_800_000.0]
    return pd.DataFrame({"High": highs, "Low": lows, "Close": closes, "Volume": vols})


class TestAiCommittee(unittest.TestCase):
    def test_stage1_compute_indicators_and_atr_stop(self):
        df = _make_oversold_uptrend_df()
        setup = ai_committee.compute_stage1_setup("0700.HK", "HK", "HKD", df)
        self.assertIsNotNone(setup)
        assert setup is not None
        self.assertEqual(setup.symbol, "0700.HK")
        self.assertGreater(setup.price, setup.sma200)
        self.assertLessEqual(setup.rsi14, 30.0)
        self.assertGreater(setup.atr14, 0.0)
        self.assertGreaterEqual(setup.stop_loss, round(setup.price * 0.92, 2))
        self.assertGreater(setup.vol_ratio, 1.5)

    def test_three_agent_committee_pipeline_structured_outputs(self):
        df = _make_oversold_uptrend_df()
        setup = ai_committee.compute_stage1_setup("AAPL", "US", "USD", df)
        assert setup is not None

        recorded_calls = []

        def fake_post(url, headers, payload, timeout):
            recorded_calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
            idx = len(recorded_calls)
            if idx == 1:
                self.assertIn({"google_search": {}}, payload.get("tools", []))
                return _FakeResponse(
                    200,
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "近14天無重大負面財報預警，維持全年指引。"}]},
                                "groundingMetadata": {"groundingChunks": [{"web": {"title": "Reuters Finance"}}]},
                            }
                        ]
                    },
                )
            if idx == 2:
                return _FakeResponse(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "短線受大盤估值回調壓力與科技股輪動影響。"}]}}]},
                )
            gen_cfg = payload.get("generationConfig", {})
            self.assertEqual(gen_cfg.get("responseMimeType"), "application/json")
            self.assertIn("responseSchema", gen_cfg)
            return _FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "verdict": "BUY",
                                                "conviction": 8,
                                                "position_size_pct": 5.5,
                                                "catalyst_summary": "基本面穩健且無負面指引修正",
                                                "bear_risk": "短線大盤科技板塊波動",
                                                "action_plan": "逢低分批建倉，跌破 ATR 停損嚴格離場",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        verdict = ai_committee.evaluate_setup_with_committee(
            setup, api_key="test-gemini-header-token", post_fn=fake_post
        )
        self.assertIsNotNone(verdict)
        assert verdict is not None
        self.assertEqual(len(recorded_calls), 3)
        for call in recorded_calls:
            self.assertEqual(call["headers"].get("x-goog-api-key"), "test-gemini-header-token")
            self.assertNotIn("key=", call["url"])
        self.assertEqual(verdict.verdict, "BUY")
        self.assertEqual(verdict.conviction, 8)
        self.assertEqual(verdict.position_size_pct, 5.5)
        self.assertEqual(verdict.grounded_sources, ("Reuters Finance",))

    def test_reject_verdict_forces_zero_position_size(self):
        v = ai_committee._normalize_verdict(
            {
                "verdict": "reject",
                "conviction": 99,
                "position_size_pct": 7.0,
                "catalyst_summary": "X",
                "bear_risk": "Guidance cut",
                "action_plan": "Skip",
            },
            "gemini-2.5-flash",
            (),
        )
        self.assertEqual(v.verdict, "REJECT")
        self.assertEqual(v.conviction, 10)
        self.assertEqual(v.position_size_pct, 0.0)

    def test_missing_key_and_upstream_429_degrade_gracefully(self):
        df = _make_oversold_uptrend_df()
        setup = ai_committee.compute_stage1_setup("MSFT", "US", "USD", df)
        assert setup is not None

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            self.assertIsNone(ai_committee.evaluate_setup_with_committee(setup))

        def fail_post(url, headers, payload, timeout):
            return _FakeResponse(429, {"error": {"code": 429}})

        res = ai_committee.evaluate_setup_with_committee(
            setup, api_key="test-key-429-fallback", models=("gemini-2.5-flash",), post_fn=fail_post
        )
        self.assertIsNone(res)

    def test_redact_log_html_escape_and_chunking(self):
        fake_gem_a = "AIza" + "SyTestSecretKey1234567890123456"
        fake_gem_b = "AIza" + "SyAnotherTestKey123456789012345"
        with patch.dict(
            os.environ,
            {
                "TELEGRAM_TOKEN": "123456:ABCdefSECRET",
                "TELEGRAM_CHAT_ID": "-10099887766",
                "GEMINI_API_KEY": fake_gem_a,
            },
            clear=False,
        ):
            masked = ai_committee.redact_log(
                f"https://api.telegram.org/bot123456:ABCdefSECRET/send?chat=-10099887766 key={fake_gem_b}"
            )
            self.assertNotIn("ABCdefSECRET", masked)
            self.assertNotIn("-10099887766", masked)
            self.assertNotIn("AnotherTestKey", masked)

        setup = ai_committee.StockSetup("A<B>", "US", "USD", 100.0, 90.0, 11.1, 25.0, 2.0, 96.0, 1.4, -3.0, -8.0)
        verdict = ai_committee.CommitteeVerdict("WATCH", 6, 1.5, "<script>", "Risk & Co", "Wait", "gemini-2.5-flash")
        report = ai_committee.format_committee_report("Test", "2026-12-19", [(setup, verdict)], "Empty")
        self.assertIn("A&lt;B&gt;", report)
        self.assertNotIn("<script>", report)

        long_msg = "\n\n".join(["Paragraph " + ("X" * 800) for _ in range(7)])
        chunks = ai_committee.chunk_telegram_message(long_msg, limit=2000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 2000 for c in chunks))

    def test_scanners_dry_run_end_to_end(self):
        df = _make_oversold_uptrend_df()
        fake_yf = unittest.mock.MagicMock()
        fake_yf.Ticker.return_value.history.return_value = df
        with patch.object(hsi_bot, "get_hsi_tickers", return_value=["0700.HK"]), patch.object(
            hsi_bot, "yf", fake_yf
        ), patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            out_hk = hsi_bot.run_hsi_scanner(dry_run=True)
            self.assertIn("0700.HK", out_hk)
            self.assertIn("純量化模式", out_hk)

        with patch.object(bot, "get_sp500_tickers", return_value=["AAPL"]), patch.object(
            bot, "yf", fake_yf
        ), patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            out_us = bot.run_quant_scanner(dry_run=True)
            self.assertIn("AAPL", out_us)


if __name__ == "__main__":
    unittest.main()
