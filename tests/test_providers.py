import base64
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from keypoint_draft import providers
from keypoint_draft.annotate import Annotator


def envelope(provider, text):
    if provider == "openai":
        return {"model": "gpt-5.4-mini", "status": "completed", "output": [
            {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": "ignore"}]},
            {"type": "message", "content": [{"type": "output_text", "text": text}]}]}
    if provider == "openrouter":
        return {"model": "openai/gpt-5.4-mini", "choices": [
            {"finish_reason": "stop", "message": {"content": text, "reasoning": "ignore"}}]}
    if provider == "anthropic":
        return {"model": "claude-sonnet-5-5", "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "ignore"}, {"type": "text", "text": text}]}
    return {"modelVersion": "gemini-3.5-flash-lite", "candidates": [
        {"finishReason": "STOP", "content": {"parts": [
            {"thought": True, "text": "ignore"}, {"text": text}]}}]}


def prediction(image, x=4, y=2):
    return json.dumps({"image": image, "instance_id": "animal_1", "keypoints": {
        "nose": {"visibility": "visible", "x": x, "y": y, "confidence": None},
        "ear": {"visibility": "occluded", "x": None, "y": None, "confidence": None},
    }})


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = self.root / "images"
        self.frames.mkdir()
        Image.new("RGB", (21, 11)).save(self.frames / "a.png")
        self.cache = self.root / "cache"
        self.points = {"nose": "Tip of the nose.", "ear": "Tip of the left ear."}
        self.session_key = "session.secret-12345"

    def test_all_four_adapters_send_selected_image_schema_credentials_and_effort(self):
        for entry in providers.provider_catalog():
            provider, model = entry["id"], entry["default_model"]
            with self.subTest(provider=provider):
                text = prediction("a.png", 1000 if provider == "gemini" else 20,
                                  1000 if provider == "gemini" else 10)
                with patch.object(providers, "_send", return_value=(200, json.dumps(envelope(provider, text)))) as send:
                    ann = Annotator(model, provider, "low", cache_dir=self.cache, api_key=self.session_key)
                    label = ann.annotate(self.frames, "mouse", self.points, instructions="Locate the white mouse.")
                request = send.call_args.args[0]
                headers = {key.lower(): value for key, value in request.header_items()}
                body = json.loads(request.data)
                self.assertIn("Locate the white mouse.", str(body))
                self.assertNotIn("confidence", str(body))
                self.assertNotIn(self.session_key, request.full_url + str(body))
                self.assertNotIn(self.session_key, next(self.cache.glob("*.json")).read_text())
                self.assertTrue(request.full_url.startswith(providers.ENDPOINTS[provider]))
                if provider == "gemini":
                    self.assertTrue(request.full_url.endswith(f"{model}:generateContent"))
                    self.assertEqual(headers["x-goog-api-key"], self.session_key)
                    config = body["generationConfig"]
                    self.assertEqual(config["thinkingConfig"]["thinkingLevel"], "LOW")
                    schema = config["responseJsonSchema"]
                    encoded = body["contents"][0]["parts"][0]["inlineData"]["data"]
                elif provider == "anthropic":
                    self.assertEqual(headers["x-api-key"], self.session_key)
                    self.assertEqual(headers["anthropic-version"], "2023-06-01")
                    self.assertEqual(body["output_config"]["effort"], "low")
                    schema = body["output_config"]["format"]["schema"]
                    self.assertIn("$defs", schema)
                    encoded = body["messages"][0]["content"][0]["source"]["data"]
                else:
                    self.assertEqual(headers["authorization"], "Bearer " + self.session_key)
                    self.assertEqual(body["reasoning"]["effort"], "low")
                    if provider == "openai":
                        self.assertIs(body["store"], False)
                        schema = body["text"]["format"]["schema"]
                        image = body["input"][0]["content"][1]["image_url"]
                    else:
                        self.assertTrue(body["provider"]["require_parameters"])
                        schema = body["response_format"]["json_schema"]["schema"]
                        image = body["messages"][0]["content"][1]["image_url"]["url"]
                    encoded = image.split(",")[1]
                self.assertEqual(list(schema["properties"]["keypoints"]["properties"]), list(self.points))
                self.assertTrue(base64.b64decode(encoded).startswith(b"\x89PNG"))
                record = label.records[0]
                self.assertEqual(record["metadata"]["status"], "ok")
                self.assertEqual(record["metadata"]["returned_model"], model)
                points = record["instances"][0]["keypoints"]
                self.assertEqual((points["nose"]["x"], points["nose"]["y"]), (20, 10))
                self.assertIsNone(points["ear"]["x"])

    def test_all_four_adapters_request_and_read_numeric_confidence(self):
        schema_paths = {
            "openai": ["text", "format", "schema"],
            "openrouter": ["response_format", "json_schema", "schema"],
            "gemini": ["generationConfig", "responseJsonSchema"],
            "anthropic": ["output_config", "format", "schema"],
        }
        proposal = json.loads(prediction("a.png"))
        proposal["keypoints"]["nose"]["confidence"] = 0.82
        proposal["keypoints"]["ear"]["confidence"] = 0
        for entry in providers.provider_catalog():
            provider, model = entry["id"], entry["default_model"]
            response = envelope(provider, json.dumps(proposal))
            with self.subTest(provider=provider), patch.object(providers, "_send", return_value=(200, json.dumps(response))) as send:
                ann = Annotator(model, provider, cache_dir=self.cache, api_key=self.session_key)
                record = ann.annotate(self.frames, "mouse", self.points, report_confidence=True).records[0]
                body = json.loads(send.call_args.args[0].data)
                self.assertIn("report confidence as a number from 0 to 1", str(body))
                schema = body
                for key in schema_paths[provider]:
                    schema = schema[key]
                point = schema["properties"]["keypoints"]["properties"]["nose"]
                if "$ref" in point:
                    point = schema["$defs"]["landmark"]
                self.assertIn("confidence", point["required"])
                self.assertEqual(point["properties"]["confidence"], {"type": "number"})
                points = record["instances"][0]["keypoints"]
                self.assertEqual(points["nose"]["confidence"], 0.82)
                self.assertEqual(points["ear"]["confidence"], 0)
                self.assertTrue(record["metadata"]["report_confidence"])

    def test_trial_batch_cache_resume_and_prompt_change(self):
        Image.new("RGB", (21, 11)).save(self.frames / "b.png")
        ann = Annotator("gpt-5.4-mini", cache_dir=self.cache, api_key=self.session_key)
        received = [(200, json.dumps(envelope("openai", prediction(image)))) for image in ["a.png", "b.png", "a.png"]]
        with patch.object(providers, "_send", side_effect=[received[0], OSError(), received[1], received[2]]) as send:
            options = {"instructions": "Use the white mouse."}
            first = ann.annotate(self.frames / "a.png", "mouse", self.points, **options).records[0]
            with self.assertRaises(providers.ProviderError):
                ann.annotate(self.frames, "mouse", self.points, **options)
            labels = ann.annotate(self.frames, "mouse", self.points, **options)
            self.assertEqual(labels.records[0], first)
            self.assertEqual(send.call_count, 3)
            revised = ann.annotate(self.frames / "a.png", "mouse", self.points, instructions="Use the grey mouse.")
            self.assertNotEqual(revised.records[0]["metadata"]["cache_key"], first["metadata"]["cache_key"])
            self.assertEqual(send.call_count, 4)
        for path in self.cache.glob("*"):
            self.assertNotIn(self.session_key, path.read_text())

    def test_missing_key_and_rejected_settings(self):
        with patch.dict(os.environ, clear=True), patch.object(providers, "_send") as send:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                Annotator("gemini-3.5-flash-lite", "gemini", cache_dir=self.cache).annotate(
                    self.frames, "mouse", self.points)
            with self.assertRaisesRegex(ValueError, "does not support"):
                Annotator("claude-sonnet-5-5", "anthropic", "none", cache_dir=self.cache)
            send.assert_not_called()

    def test_redaction_default_effort_and_env_fallback(self):
        key = "sensitive-test-token"
        escaped = json.dumps({"error": {"message": "Unsupported settings for " + key}}).replace("sensitive", "\\u0073ensitive")
        with patch.dict(os.environ, {"GEMINI_API_KEY": key}), patch.object(providers, "_send", return_value=(400, escaped)) as send:
            with self.assertRaisesRegex(providers.ProviderError, "Unsupported settings") as cm:
                Annotator("gemini-3.5-flash-lite", "gemini", cache_dir=self.cache).annotate(
                    self.frames, "mouse", self.points)
        self.assertNotIn(key, str(cm.exception))
        request = send.call_args.args[0]
        self.assertEqual(request.get_header("X-goog-api-key"), key)
        self.assertNotIn("thinkingConfig", json.loads(request.data)["generationConfig"])
        self.assertFalse(list(self.cache.glob("*.json")))

    def test_truncated_and_refused_outputs_are_retryable(self):
        messages = {"openai": {"status": "incomplete"}, "anthropic": {"stop_reason": "max_tokens"},
                    "openrouter": {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]},
                    "gemini": {"promptFeedback": {"blockReason": "SAFETY"}}}
        for provider, raw in messages.items():
            with self.subTest(provider=provider), self.assertRaisesRegex(providers.ProviderError, "no complete annotation"):
                providers._result(provider, raw)

    def test_resized_non_square_image_maps_to_source_pixel_centers(self):
        ann = Annotator("gpt-5.4-mini", cache_dir=self.cache, api_key=self.session_key, max_side=10)
        with patch.object(providers, "_send", return_value=(200, json.dumps(envelope("openai", prediction("a.png", 9, 4))))):
            points = ann.annotate(self.frames, "mouse", self.points).records[0]["instances"][0]["keypoints"]
        self.assertAlmostEqual(points["nose"]["x"], 9.5 * 21 / 10 - .5)
        self.assertAlmostEqual(points["nose"]["y"], 4.5 * 11 / 5 - .5)


if __name__ == "__main__":
    unittest.main()
