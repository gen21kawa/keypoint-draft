"""Catalog discovery must not make inference requests or offer media-only models."""

import unittest
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit
from unittest.mock import Mock

from keypoint_draft.catalog_gemini_router import fetch_gemini, fetch_openrouter


def gemini(name, methods=("generateContent",)):
    return {"name": "models/" + name, "supportedGenerationMethods": list(methods)}


def router(name, *, inputs=("text", "image"), outputs=("text",), params=("structured_outputs",)):
    return {"id": name, "created": 12345,
            "architecture": {"input_modalities": list(inputs), "output_modalities": list(outputs)},
            "supported_parameters": list(params)}


class CatalogTests(unittest.TestCase):
    def test_google_pagination_capabilities_and_documented_release_dates(self):
        first = {"models": [
            gemini("gemini-4-neon"), gemini("gemini-3.8-flash-tts"), gemini("gemini-2.5-flash-image"),
            gemini("gemini-omni-1.2-flash"), gemini("gemini-4-live"), gemini("gemini-embedding-2"),
            gemini("gemini-4-carbon", ["countTokens"]), gemini("gemini-robotics-er-2-streaming-preview"),
        ], "nextPageToken": "opaque +/&?="}
        second = {"models": [gemini("gemini-5-pro-preview"), gemini("gemini-2.5-flash-lite"),
                             gemini("gemini-5-flash-2026-12-01"), gemini("gemini-pro-latest")]}
        get = Mock(side_effect=[first, second])
        models = fetch_gemini("session-key", get)
        self.assertEqual([m["id"] for m in models], ["gemini-4-neon", "gemini-5-pro-preview",
                         "gemini-2.5-flash-lite", "gemini-5-flash-2026-12-01", "gemini-pro-latest"])
        self.assertEqual(models[0]["released"], int(datetime(2026, 11, 18, tzinfo=timezone.utc).timestamp()))
        self.assertEqual(models[0]["efforts"], ["low", "medium", "high", "xhigh"])
        self.assertIsNone(models[1]["released"])
        self.assertEqual(models[2]["efforts"], [])
        self.assertEqual(models[3]["released"], int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()))
        self.assertIsNone(models[4]["released"])
        for call in get.call_args_list:
            url, headers = call.args
            self.assertEqual(urlsplit(url).path, "/v1beta/models")
            self.assertEqual(urlsplit(url).hostname, "generativelanguage.googleapis.com")
            self.assertEqual(headers, {"x-goog-api-key": "session-key"})
            self.assertNotIn("session-key", url)
        self.assertEqual(parse_qs(urlsplit(get.call_args.args[0]).query)["pageToken"], ["opaque +/&?="])

    def test_repeated_google_page_fails_without_exposing_credentials(self):
        get = Mock(return_value={"nextPageToken": "duplicate"})
        with self.assertRaisesRegex(ValueError, "page token"):
            fetch_gemini("secret", get)
        self.assertEqual(get.call_count, 2)

    def test_public_and_authenticated_router_lists_use_capability_metadata(self):
        vision = router("example/vision", params=["reasoning", "structured_outputs", "response_format"])
        vision["reasoning"] = {"supported_efforts": ["xhigh", "low", "future-mode"]}
        undated = router("example/no-date")
        undated["created"] = None
        data = [vision, undated, router("example/no-image", inputs=["text"]), router("maker/vision:batch"),
                router("example/speech", outputs=["audio"]), router("example/json-mode", params=["response_format"]),
                {**router("example/decisions"), "endpoints": ["/api/v1/decisions"]}, router("openrouter/auto"), router("openrouter/free"), router("@preset/mine")]
        for key, path, headers in [(None, "/api/v1/models", {}),
                                   ("key", "/api/v1/models/user", {"Authorization": "Bearer key"})]:
            get = Mock(return_value={"data": data})
            self.assertEqual(fetch_openrouter(key, get), [
                {"id": "example/vision", "released": 12345, "efforts": ["low", "xhigh"]},
                {"id": "example/no-date", "released": None, "efforts": []},
            ])
            url, sent_headers = get.call_args.args
            self.assertEqual(urlsplit(url).path, path)
            self.assertEqual(urlsplit(url).hostname, "openrouter.ai")
            self.assertEqual(sent_headers, headers)
            self.assertNotIn("key", url)
            self.assertEqual(parse_qs(urlsplit(url).query)["output_modalities"], ["text"])


if __name__ == "__main__":
    unittest.main()
