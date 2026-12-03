"""Local catalog refresh, account isolation and credential handling."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from keypoint_draft.catalog import ModelCatalog
from keypoint_draft.providers import provider_catalog, validate_model
from keypoint_draft.server import create_app


class ModelCatalogTests(unittest.TestCase):
    def test_live_rows_sorted_newest_then_undated_with_deduplication(self):
        rows = [{"id": "unknown", "released": None}, {"id": "z", "released": 10},
                {"id": "b", "released": 30}, {"id": "b", "released": 3},
                {"id": "a", "released": 30, "efforts": ["max", "not-an-effort", "low"]},
                {"id": "z", "released": 20}, {"id": "older", "released": 4}]
        with patch.dict("keypoint_draft.catalog.FETCHERS", {"openai": Mock(return_value=rows)}):
            data = ModelCatalog().list_models("openai", "fake-key")
        self.assertEqual(data["source"], "live")
        self.assertEqual([(m["id"], m["released"]) for m in data["models"]],
                         [("a", 30), ("b", 30), ("z", 20), ("older", 4), ("unknown", None)])
        self.assertEqual(data["models"][0]["efforts"], ["low", "max"])

    def test_live_effort_added_since_release_can_still_be_selected(self):
        row = {"id": "z-ai/glm-5.4", "released": 100, "efforts": ["medium"]}
        with patch.dict("keypoint_draft.catalog.FETCHERS", {"openrouter": Mock(return_value=[row])}):
            model = ModelCatalog().list_models("openrouter", "test-key")["models"][0]
        self.assertEqual(model["efforts"], ["medium"])
        validate_model("openrouter", model["id"], "medium")

    def test_fifteen_minute_cache_and_forced_refresh(self):
        fetch = Mock(side_effect=[[{"id": f"model-{i}", "released": i}] for i in range(1, 4)])
        with patch.dict("keypoint_draft.catalog.FETCHERS", {"openai": fetch}), patch("keypoint_draft.catalog.monotonic") as clock:
            catalog = ModelCatalog()
            clock.return_value = 100
            self.assertEqual(catalog.list_models("openai", "account")["source"], "live")
            clock.return_value = 999
            self.assertEqual(catalog.list_models("openai", "account")["source"], "cached")
            self.assertEqual(fetch.call_count, 1)
            clock.return_value = 1000
            self.assertEqual(catalog.list_models("openai", "account")["models"][0]["id"], "model-2")
            clock.return_value = 1001
            self.assertEqual(catalog.list_models("openai", "account", force=True)["models"][0]["id"], "model-3")
            self.assertEqual(fetch.call_count, 3)

    def test_errors_never_expose_another_accounts_models_or_error_content(self):
        secrets = ("private-account-a-key", "private-account-b-key")
        body = json.dumps({"data": [{"id": "ft:gpt-4.1:private:poses:first", "created": 12}]})
        denied = json.dumps({"error": {"message": "echoed credential " + secrets[1]}})
        with patch("keypoint_draft.catalog._send", side_effect=[(200, body), (401, denied), (503, denied)]):
            catalog = ModelCatalog()
            first = catalog.list_models("openai", secrets[0])
            wrong_account = catalog.list_models("openai", secrets[1])
            self.assertEqual(wrong_account["source"], "fallback")
            self.assertIn("401", wrong_account["message"])
            private_id = first["models"][0]["id"]
            self.assertNotIn(private_id, json.dumps(wrong_account))
            cached = catalog.list_models("openai", secrets[0], force=True)
            self.assertEqual(cached["source"], "cached")
            self.assertEqual(cached["models"], first["models"])
            for key in secrets:
                self.assertNotIn(key, json.dumps([first, wrong_account, cached]))

    def test_missing_keys_use_bundled_models_without_contacting_direct_providers(self):
        catalog = ModelCatalog()
        with patch.dict(os.environ, {}, clear=True), patch("keypoint_draft.catalog._send") as transport:
            for entry in provider_catalog():
                if entry["id"] == "openrouter":
                    continue
                with self.subTest(provider=entry["id"]):
                    result = catalog.list_models(entry["id"])
                    self.assertEqual(result["source"], "fallback")
                    self.assertEqual(result["models"], entry["models"])
                    dates = [m["released"] for m in result["models"]]
                    self.assertEqual(dates, sorted(dates, reverse=True))
                    self.assertGreater(len(dates), 2)
            transport.assert_not_called()

    def test_empty_successful_catalog_and_public_openrouter_listing(self):
        with patch.dict(os.environ, {}, clear=True), patch("keypoint_draft.catalog._send", return_value=(200, '{"data":[]}')) as transport:
            reply = ModelCatalog().list_models("openrouter")
            self.assertEqual(reply["source"], "live")
            self.assertEqual(reply["models"], [])
            self.assertIn("custom", reply["message"].lower())
            request = transport.call_args.args[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertTrue(request.full_url.startswith("https://openrouter.ai/api/v1/models?"))
            self.assertIsNone(request.get_header("Authorization"))


class CatalogRouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = create_app(demo_dir=self.root / "demo").test_client()

    def test_saved_session_pasted_and_environment_keys(self):
        keys = ["environment-test-key", "session-test-key", "pasted-test-key"]
        requests = []

        def get_list(request, **_):
            requests.append(request)
            return 200, json.dumps({"data": [{"id": "gpt-6.2-astra", "created": 100}]})

        def refresh(**fields):
            response = self.client.post("/api/models", json={"provider": "openai", "force": True, **fields})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()["source"], "live")
            for key in keys:
                self.assertNotIn(key.encode(), response.data)

        with patch.dict(os.environ, {"OPENAI_API_KEY": keys[0]}), patch("keypoint_draft.catalog._send", side_effect=get_list):
            project = self.client.post("/api/demo", json={}).get_json()["project"]
            refresh()
            cfg = dict(project["config"], provider="openai", model="gpt-6.2-astra")
            self.assertEqual(self.client.post("/api/settings", json={"config": cfg, "api_key": keys[1],
                             "project_id": project["id"]}).status_code, 200)
            refresh(api_key=" ")
            refresh(api_key=keys[2])
            refresh()
            self.assertEqual([req.get_header("Authorization") for req in requests],
                             ["Bearer " + key for key in [*keys, keys[1]]])
            for req in requests:
                self.assertEqual((req.full_url, req.get_method(), req.data), ("https://api.openai.com/v1/models", "GET", None))
        serialized = self.client.get("/api/state").data
        for key in keys:
            self.assertNotIn(key.encode(), serialized)
            for file in self.root.rglob("*"):
                if file.is_file():
                    self.assertNotIn(key.encode(), file.read_bytes())

    def test_only_valid_local_json_can_start_discovery(self):
        with patch("keypoint_draft.catalog._send") as transport:
            self.assertEqual(self.client.get("/api/models").status_code, 405)
            self.assertEqual(self.client.post("/api/models", data="no").status_code, 415)
            for data in ({}, {"provider": "bogus"}, {"provider": []}, {"provider": "openai", "api_key": 123},
                         {"provider": "gemini", "force": "yes"}):
                self.assertEqual(self.client.post("/api/models", json=data).status_code, 400)
            self.assertEqual(self.client.post("/api/models", json={"provider": "openrouter"},
                                             headers={"Origin": "https://unrelated.example"}).status_code, 403)
            transport.assert_not_called()
