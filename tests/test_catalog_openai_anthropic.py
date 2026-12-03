"""Account model listings, without annotation requests or provider credentials."""

import unittest
from unittest.mock import Mock

from keypoint_draft.catalog_openai_anthropic import fetch_anthropic, fetch_openai, openai_efforts


class CatalogTests(unittest.TestCase):
    def test_openai_list_filters_by_responses_vision_and_structured_outputs(self):
        accepted = ["gpt-6.2-astra", "gpt-6.3-sol", "gpt-5.5-pro", "gpt-4.1-mini-2025-04-14",
                    "ft:gpt-4o-mini-2024-07-18:lab:poses:abc", "o3", "gpt-5.3-codex", "gpt-5.4-mini",
                    "chat-latest", "gpt-5.2-codex", "gpt-5.1-codex-max"]
        omitted = ["gpt-image-2", "gpt-5.4-pro", "gpt-5.2-pro", "gpt-4o-2024-05-13", "o3-mini",
                   "gpt-4o-audio-preview", "ft:gpt-3.5-turbo:lab", "gpt-4o-mini-tts", "gpt-6-cyber",
                   "gpt-4-turbo", "chatgpt-4o-latest", "gpt-5-search-api", "gpt-3.5-turbo", "o3-deep-research"]
        rows = [{"id": name, "created": i + 1} for i, name in enumerate(accepted + omitted)]
        rows += [None, [], {}, {"id": 7}, {"id": "gpt-5-pro", "created": 101, "shutdown_date": "2001-01-01"},
                 {"id": "gpt-5.6", "created": None, "shutdown_date": "2999-01-01"}]
        get_page = Mock(return_value={"data": rows})
        models = fetch_openai("test-key", get_page)
        get_page.assert_called_once_with("https://api.openai.com/v1/models", {"Authorization": "Bearer test-key"})
        self.assertEqual([m["id"] for m in models], [*accepted, "gpt-5.6"])
        self.assertEqual(models[0]["released"], 1)
        self.assertIsNone(models[-1]["released"])
        self.assertEqual(models[0]["efforts"], ["low", "medium", "high", "xhigh", "max"])
        self.assertEqual(models[3]["efforts"], [])
        self.assertEqual(openai_efforts("gpt-5.4-mini-2026-03-17"), openai_efforts("gpt-5.4-mini"))
        self.assertIsNone(openai_efforts("unrecognized"))

    def test_anthropic_capabilities_dates_efforts_and_cursor_pagination(self):
        supported = {"supported": True}
        capabilities = {"image_input": supported, "structured_outputs": supported,
                        "effort": {"supported": True, "low": supported, "medium": None, "high": supported}}
        response = {"id": "claude-new-model", "created_at": "2026-11-09T00:00:00Z", "capabilities": capabilities}
        valid = dict(response, id="claude-fable-5-2", capabilities=None, created_at="1970-01-01T00:00:00Z")
        disabled = dict(response, id="claude-opus-5-5", capabilities={**capabilities, "image_input": {"supported": False}})
        text = dict(response, capabilities={**capabilities, "structured_outputs": {"supported": False}})
        get_page = Mock(side_effect=[
            {"data": [response, disabled, text, None, {"id": []}, dict(response, capabilities={"image_input": None})], "has_more": True, "last_id": "cursor&value"},
            {"data": [valid, dict(response, lifecycle="retired"), {"id": "older-incompatible"}], "has_more": False},
        ])
        models = fetch_anthropic("test-key", get_page)
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        self.assertEqual(get_page.call_args_list[0].args, ("https://api.anthropic.com/v1/models?limit=1000", headers))
        self.assertEqual(get_page.call_args_list[1].args, ("https://api.anthropic.com/v1/models?limit=1000&after_id=cursor%26value", headers))
        self.assertEqual(models, [
            {"id": "claude-new-model", "released": 1794182400, "efforts": ["low", "high"]},
            {"id": "claude-fable-5-2", "released": None},
        ])

    def test_anthropic_rejects_missing_and_repeated_page_cursors(self):
        for cursor in ("", "again"):
            get_page = Mock(return_value={"data": [], "has_more": True, "last_id": cursor})
            with self.assertRaisesRegex(ValueError, "cursor"):
                fetch_anthropic("test-key", get_page)
            self.assertEqual(get_page.call_count, 2 if cursor else 1)
