"""Exercise project accounting through the editor's normal Run model action."""

import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from PIL import Image

import test_project
from keypoint_draft.server import create_app


class AnnotationCostTests(unittest.TestCase):
    def setUp(self):
        self.app = test_project.ProjectTest()
        self.app.setUp()
        self.addCleanup(self.app.doCleanups)
        self.images = self.app.parent / "images"
        self.images.mkdir()
        Image.new("RGB", (16, 12)).save(self.images / "sample.png")
        project = self.open(self.images)
        self.original = {**project["config"], "provider": "openrouter", "model": "example/vision"}
        self.project = self.configure(project, self.original)
        self.frame = self.project["frames"][0]["id"]

    def open(self, path):
        return self.app.post("/api/open", {"image_dir": str(path)})["project"]

    def configure(self, project, config):
        return self.app.post("/api/settings", {
            "project_id": project["id"], "config": config, "api_key": "test-credential",
        })["project"]

    def run_frame(self):
        return self.app.run_job(self.project, self.frame)

    def response(self, cost, *, reason="stop"):
        points = {p["name"]: {"x": 2, "y": 3, "visibility": "visible"} for p in self.original["keypoints"]}
        content = json.dumps({"image": "sample.png", "instance_id": "animal_1", "keypoints": points})
        usage = {} if cost is None else {"cost": cost}
        return 200, json.dumps({"usage": usage, "choices": [{"finish_reason": reason, "message": {"content": content}}]})

    def test_both_cache_paths_are_free_and_project_totals_survive_reopen(self):
        with patch("keypoint_draft.providers._send", side_effect=[
            self.response(0.00123456), self.response(0.00000007),
        ]) as send:
            state = self.run_frame()
            self.assertIsNone(state["job"]["error"])
            costs = state["project"]["costs"]
            self.assertEqual(costs["last_run"]["kind"], "reported")
            self.assertEqual(Decimal(costs["last_run"]["usd"]), Decimal("0.00123456"))
            self.assertEqual(self.run_frame()["project"]["costs"]["last_run"]["kind"], "cached")
            self.project = self.configure(self.project, {**self.original, "prompt": "Focus on the ears."})
            costs = self.run_frame()["project"]["costs"]
            self.assertEqual(Decimal(costs["last_run"]["usd"]), Decimal("0.00000007"))
            self.project = self.configure(self.project, self.original)
            costs = self.run_frame()["project"]["costs"]
            self.assertEqual((costs["last_run"]["kind"], Decimal(costs["last_run"]["usd"])), ("cached", 0))
            self.assertEqual(Decimal(costs["total_usd"]), Decimal("0.00123463"))
            self.assertEqual(send.call_count, 2)

        self.app.client = create_app(demo_dir=self.app.demo_dir).test_client()
        reopened = self.open(self.images)
        self.assertEqual(reopened["costs"], costs)
        demo = self.app.project()
        self.assertIsNone(demo["costs"]["last_run"])
        self.assertEqual(Decimal(demo["costs"]["total_usd"]), 0)
        self.assertNotIn("test-credential", json.dumps(reopened))

    def test_billable_incomplete_response_and_unknown_attempt_survive_retry(self):
        with patch("keypoint_draft.providers._send", side_effect=[
            self.response(0.002, reason="length"), OSError("Lost connection"), self.response(0.003),
        ]):
            failed = self.run_frame()
            self.assertIsNotNone(failed["job"]["error"])
            self.assertEqual(Decimal(failed["project"]["costs"]["total_usd"]), Decimal("0.002"))
            self.assertFalse(self.app.frame(self.project, self.frame)["annotated"])
            disconnected = self.run_frame()
            self.assertIsNotNone(disconnected["job"]["error"])
            costs = disconnected["project"]["costs"]
            self.assertEqual(costs["unknown_runs"], 1)
            self.assertIsNone(costs["last_run"]["usd"])
            completed = self.run_frame()
            self.assertIsNone(completed["job"]["error"])
            self.assertEqual(completed["project"]["costs"]["unknown_runs"], 1)
            self.assertEqual(Decimal(completed["project"]["costs"]["total_usd"]), Decimal("0.005"))

    def test_direct_price_estimate_uses_returned_model_and_combines_with_reported_cost(self):
        self.project = self.configure(self.project, {**self.original, "provider": "openai", "model": "gpt-5.4-mini"})
        raw = {
            "model": "gpt-5.4-mini-2026-03-17", "status": "incomplete",
            "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 200}, "output_tokens": 100},
        }
        with patch("keypoint_draft.providers._send", return_value=(200, json.dumps(raw))):
            costs = self.run_frame()["project"]["costs"]
        self.assertEqual(costs["last_run"]["kind"], "estimated")
        self.assertEqual(Decimal(costs["total_usd"]), Decimal("0.001065"))
        self.project = self.configure(self.project, self.original)
        with patch("keypoint_draft.providers._send", return_value=self.response(0.0001)):
            costs = self.run_frame()["project"]["costs"]
        self.assertEqual(costs["estimated_runs"], 1)
        self.assertEqual(costs["last_run"]["kind"], "reported")
        self.assertEqual(Decimal(costs["total_usd"]), Decimal("0.001165"))
