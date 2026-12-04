import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from keypoint_draft.project import Project
from test_project_compat import make_old_project


class ProjectCostTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def project(self, name="images"):
        folder = self.root / name
        folder.mkdir()
        Image.new("RGB", (24, 12)).save(folder / "mouse.png")
        return Project(folder)

    def test_total_survives_model_changes_reopen_and_cache_replays(self):
        project = self.project()
        self.assertEqual(project.state()["costs"], {
            "total_usd": "0", "estimated_runs": 0, "unknown_runs": 0,
            "legacy_untracked": False, "last_run": None,
        })
        first = ("a", 1, "openrouter", "model-a")
        project.begin_cost(*first)
        project.record_cost(*first, {"kind": "reported", "usd": "0.000000123456789"})
        project.configure({**project.state()["config"], "model": "model-b"})
        second = ("b", 1, "openai", "model-b")
        project.begin_cost(*second)
        project.record_cost(*second, {"kind": "estimated", "usd": "0.123456789"})
        project.record_cost("c", 1, "openai", "model-b", {"kind": "cached", "usd": "0"})
        costs = Project(project.root).state()["costs"]
        self.assertEqual(costs["total_usd"], "0.123456912456789")
        self.assertEqual((costs["estimated_runs"], costs["unknown_runs"]), (1, 0))
        self.assertFalse(costs["legacy_untracked"])
        self.assertEqual(costs["last_run"], {
            "frame_id": 1, "provider": "openai", "model": "model-b", "kind": "cached", "usd": "0",
        })
        self.assertIsNone(self.project("separate-images").state()["costs"]["last_run"])

    def test_interrupted_attempt_is_unknown_and_retries_are_idempotent(self):
        project = self.project()
        first = ("a", 1, "openai", "model-a")
        second = ("b", 1, "openai", "model-a")
        project.begin_cost(*first)
        reopened = Project(project.root)
        self.assertEqual(reopened.state()["costs"]["unknown_runs"], 1)
        self.assertEqual(reopened.state()["costs"]["last_run"]["kind"], "unknown")
        self.assertTrue(reopened.state()["costs"]["last_run"]["pending"])
        reopened.begin_cost(*first)
        reopened.record_cost(*second, {"kind": "unknown", "usd": None})
        self.assertEqual(project.state()["costs"]["unknown_runs"], 2)

        receipt = {"kind": "reported", "usd": "0.12"}
        with ThreadPoolExecutor(max_workers=3) as pool:
            writers = [pool.submit(project.record_cost, *first, receipt) for _ in range(3)]
            for result in writers:
                result.result()
        # Finalizing an earlier pending entry cannot overwrite the most recent
        # run, and a duplicate delivery cannot turn a final receipt into a charge.
        reopened.record_cost(*second, receipt)
        reopened.begin_cost(*first)
        costs = reopened.state()["costs"]
        self.assertEqual((costs["total_usd"], costs["unknown_runs"]), ("0.12", 1))
        self.assertEqual(costs["last_run"]["kind"], "unknown")
        self.assertIsNone(costs["last_run"]["usd"])
        self.assertNotIn("pending", costs["last_run"])
        reopened.begin_cost("denied", 1, "anthropic", "model-c")
        reopened.record_cost("denied", 1, "anthropic", "model-c", {"kind": "rejected", "usd": "0"})
        self.assertEqual(reopened.state()["costs"]["unknown_runs"], 1)
        self.assertEqual(reopened.state()["costs"]["last_run"]["kind"], "rejected")

    def test_existing_project_keeps_a_permanent_tracking_start_boundary(self):
        images = self.root / "old"
        make_old_project(images)
        project = Project(images)
        self.assertTrue(project.state()["costs"]["legacy_untracked"])
        self.assertIsNone(project.state()["costs"]["last_run"])
        project.record_cost("demo", 1, "mock", "demo", {"kind": "demo", "usd": "0"})
        reopened = Project(images)
        self.assertEqual(reopened.state()["costs"]["total_usd"], "0")
        self.assertTrue(reopened.state()["costs"]["legacy_untracked"])
        self.assertTrue(reopened.frame(1)["reviewed"])
