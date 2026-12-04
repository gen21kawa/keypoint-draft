import json
import os
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock, patch

from keypoint_draft import providers
from keypoint_draft.billing import response_receipt


class BillingTests(unittest.TestCase):
    def assert_cost(self, provider, requested, usage, usd, **response):
        field = "usageMetadata" if provider == "gemini" else "usage"
        receipt = response_receipt(provider, requested, {field: usage, **response}, 200)
        self.assertEqual(receipt["kind"], "estimated")
        self.assertEqual(Decimal(receipt["usd"]), Decimal(usd))

    def test_every_menu_preset_is_priced(self):
        for provider, models in providers.PRESETS.items():
            for model in models:
                with self.subTest(provider=provider, model=model):
                    if provider == "openrouter":
                        raw = {"usage": {"cost": 0.001}}
                    elif provider == "gemini":
                        raw = {"usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1}}
                    else:
                        raw = {"usage": {"input_tokens": 1, "output_tokens": 1}}
                    receipt = response_receipt(provider, model, raw, 200)
                    self.assertIsNotNone(receipt["usd"])

    def test_openai_cache_and_reasoning(self):
        # 300 ordinary inputs, 100 reads, 600 writes; output already counts reasoning.
        usage = {"input_tokens": 1000, "output_tokens": 150,
                 "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 600,
                                          "cache_write_tokens_details": {"ttl_30m_tokens": 100, "ttl_12h_tokens": 500}},
                 "output_tokens_details": {"reasoning_tokens": 50}}
        self.assert_cost("openai", "gpt-6.2-sol", usage, ".00486")
        usage["input_tokens_details"].pop("cache_write_tokens_details")
        self.assert_cost("openai", "ignored", usage, ".00361", model="gpt-6.2-sol-2026-11-17")

    def test_openai_dated_default_and_long_prompt(self):
        self.assert_cost("openai", "gpt-5.4-mini-2026-03-17",
                         {"input_tokens": 100, "output_tokens": 10}, ".00012")
        self.assert_cost("openai", "gpt-6.2-astra",
                         {"input_tokens": 300000, "output_tokens": 100}, "4.806")

    def test_gemini_thoughts_cache_and_long_context(self):
        usage = {"promptTokenCount": 1000, "cachedContentTokenCount": 100,
                 "candidatesTokenCount": 150, "thoughtsTokenCount": 50}
        self.assert_cost("gemini", "gemini-4-neon", usage, ".005715")
        self.assert_cost("gemini", "gemini-4-neon", usage, ".002715", candidates=[{"finishReason": "SAFETY"}])
        self.assert_cost("gemini", "gemini-3.1-pro-preview", {"promptTokenCount": 300000, "totalTokenCount": 300100},
                         "1.2018")
        for status, extra in [(200, {"promptFeedback": {"blockReason": "SAFETY"}}),
                              (200, {"candidates": [{"finishReason": "OTHER"}]}), (500, {})]:
            receipt = response_receipt("gemini", "gemini-4-neon", {"usageMetadata": usage, **extra}, status)
            self.assertEqual(receipt, {"kind": "rejected", "usd": "0"})

    def test_gemini_scheduled_rate_change(self):
        usage = {"promptTokenCount": 1000, "candidatesTokenCount": 200}
        for year, cost in [(2026, ".0015"), (2027, ".003")]:
            with self.subTest(year=year), patch("keypoint_draft.billing.datetime") as clock:
                clock.now.return_value = datetime(year, 1, 1, tzinfo=timezone.utc)
                self.assert_cost("gemini", "gemini-3.8-flash", usage, cost)

    def test_claude_disjoint_input_categories_and_long_context(self):
        usage = {"input_tokens": 100, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 300,
                 "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
                 "output_tokens": 50, "output_tokens_details": {"thinking_tokens": 25}}
        self.assert_cost("anthropic", "claude-sonnet-5-5", usage, ".00177")
        self.assert_cost("anthropic", "claude-haiku-5-5", {**usage, "input_tokens": 100000}, ".0503975")

    def test_unknown_cost_and_true_zero(self):
        for provider, model, raw in [
            ("openai", "gpt-6.2-astra", {}),
            ("openai", "gpt-6.2-sol-pro", {"usage": {"input_tokens": 50, "output_tokens": 20}}),
            ("openai", "gpt-6.2-sol", {"service_tier": "priority", "usage": {"input_tokens": 2, "output_tokens": 1}}),
            ("gemini", "gemini-4-neon", {"usageMetadata": {"promptTokenCount": 1}}),
            ("anthropic", "claude-sonnet-5-5", {"usage": {"input_tokens": -1, "output_tokens": 1}}),
            ("openrouter", "custom/id", {"usage": {"cost": "NaN"}}),
            ("openrouter", "custom/id", {"usage": {"cost": False}}),
            ("openrouter", "custom/id", {"usage": {"cost": 0, "is_byok": True}}),
        ]:
            with self.subTest(provider=provider, raw=raw):
                self.assertEqual(response_receipt(provider, model, raw, 200), {"kind": "unknown", "usd": None})
        self.assertEqual(response_receipt("openrouter", "any/model", {"usage": {"cost": 0}}, 200),
                         {"kind": "reported", "usd": "0"})

    def test_openrouter_upstream_charge_only_added_for_byok(self):
        usage = {"cost": 0.001, "cost_details": {"upstream_inference_cost": 0.02}, "is_byok": False}
        self.assertEqual(response_receipt("openrouter", "custom/id", {"usage": usage}, 200),
                         {"kind": "reported", "usd": "0.001"})
        usage["is_byok"] = True
        self.assertEqual(response_receipt("openrouter", "custom/id", {"usage": usage}, 200),
                         {"kind": "estimated", "usd": "0.021"})

    def test_callbacks_on_attempt_and_incomplete_response(self):
        callbacks = Mock()
        opts = dict(provider="openrouter", model="custom/id", reasoning_effort=None, prompt="test",
                    image_bytes=b"", schema={}, on_send=callbacks.send, on_response=callbacks.receive)
        with patch.dict(os.environ, clear=True), self.assertRaises(ValueError):
            providers.infer(**opts)
        self.assertFalse(callbacks.mock_calls)
        opts["api_key"] = "example-key"
        raw = {"usage": {"cost": 0.000000012}, "choices": [{"finish_reason": "length", "message": {}}]}
        for result, expected in [
            ((200, json.dumps(raw)), {"kind": "reported", "usd": "1.2E-8"}),
            ((401, "{}"), {"kind": "rejected", "usd": "0"}),
            ((503, "{}"), {"kind": "unknown", "usd": None}),
            (OSError("timed out waiting"), {"kind": "unknown", "usd": None}),
        ]:
            with self.subTest(result=result), patch.object(providers, "_send", side_effect=[result]), \
                    self.assertRaises(providers.ProviderError):
                providers.infer(**opts)
            self.assertEqual([c[0] for c in callbacks.mock_calls], ["send", "receive"])
            callbacks.receive.assert_called_once_with(expected)
            callbacks.reset_mock()
