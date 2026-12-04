"""Verify confirmed annotation batches against the real project cache and cost ledger."""

import json
import unittest
from decimal import Decimal
from threading import Event
from unittest.mock import patch

from PIL import Image

import test_project
from keypoint_draft.server import create_app
from test_video import write_video


class RunAllTests(unittest.TestCase):
    def setUp(self):
        self.app = test_project.ProjectTest()
        self.app.setUp()
        self.addCleanup(self.app.doCleanups)
        self.images = self.app.parent / "images"
        (self.images / "nested").mkdir(parents=True)
        for name in ("a.png", "b.png", "nested/c.png"):
            Image.new("RGB", (18, 13)).save(self.images / name)
        self.open_folder()
        self.send = self.enterContext(patch("keypoint_draft.providers._send"))

    def open_folder(self):
        project = self.app.post("/api/open", {"image_dir": str(self.images)})["project"]
        self.configure(project, {**project["config"], "provider": "openrouter", "model": "example/vision"})

    def configure(self, project, config):
        self.project = self.app.post("/api/settings", {
            "project_id": project["id"], "config": config, "api_key": "offline-test-key",
        })["project"]
        self.context = {"project_id": self.project["id"], "config_id": self.project["config_id"]}

    def response(self, frame, reason="stop"):
        points = {p["name"]: {"x": 2, "y": 3, "visibility": "visible"} for p in self.project["config"]["keypoints"]}
        body = {"image": frame["name"], "instance_id": "animal_1", "keypoints": points}
        return 200, json.dumps({"usage": {"cost": 0.001}, "choices": [
            {"finish_reason": reason, "message": {"content": json.dumps(body)}}]})

    def preview(self, *, pending):
        plan = self.app.post("/api/run-all/preview", self.context)
        total = len(self.project["frames"])
        self.assertEqual((plan["total"], plan["pending"], plan["current"]), (total, pending, total - pending))
        return plan["token"]

    def start(self, token):
        return self.app.post("/api/run-all", {**self.context, "token": token})["job"]

    def finish(self, token, done):
        self.start(token)
        state = self.app.wait_job()
        job = state["job"]
        self.assertIsNone(job["error"])
        self.assertEqual((job["mode"], job["done"], job["total"]), ("all", done, done))
        return state["project"]

    def edit(self, frame, x, **options):
        frame_id = frame["id"]
        revision = self.app.frame(self.project, frame_id)["revision"]
        return self.app.post(f"/api/frame/{frame_id}", {
            "project_id": self.project["id"], "revision": revision, **options,
            "points": {"nose": {"x": x, "y": 1, "visibility": "visible"}},
        })

    def test_batch_covers_folder_preserves_edits_and_reuses_both_caches(self):
        first, second, third = self.project["frames"]
        self.send.side_effect = [self.response(frame) for frame in (first, second, third, second)]
        self.app.run_job(self.project, first["id"])
        reviewed = self.edit(first, 10, reviewed=True)
        self.edit(third, 11)
        token = self.preview(pending=2)
        self.assertEqual(self.send.call_count, 1)
        result = self.finish(token, 2)
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(Decimal(result["costs"]["total_usd"]), Decimal("0.003"))
        self.assertEqual(self.app.frame(self.project, first["id"]), reviewed)
        last = self.app.frame(self.project, third["id"])
        self.assertEqual((last["points"]["nose"]["x"], last["points"]["left_ear"]["x"]), (11, 2))
        self.preview(pending=0)

        original = self.project["config"]
        self.configure(self.project, {**original, "prompt": "Focus on ears."})
        self.app.run_job(self.project, second["id"])
        self.configure(self.project, original)
        result = self.finish(self.preview(pending=1), 1)
        self.assertEqual(self.send.call_count, 4)
        self.assertEqual(Decimal(result["costs"]["total_usd"]), Decimal("0.004"))
        self.assertEqual(result["costs"]["last_run"]["kind"], "cached")
        self.finish(self.preview(pending=0), 0)
        self.assertEqual(self.send.call_count, 4)

    def test_requires_fresh_confirmation_and_rejects_replay_after_failure(self):
        token = self.preview(pending=3)
        self.configure(self.project, {**self.project["config"], "prompt": "Different instructions."})
        for body in (self.context, {**self.context, "token": token}):
            self.assertIn(self.app.client.post("/api/run-all", json=body).status_code, (400, 409))
        self.send.assert_not_called()

        token = self.preview(pending=3)
        self.send.side_effect = [OSError("interrupted")]
        self.start(token)
        self.assertIsNotNone(self.app.wait_job()["job"]["error"])
        # The set of pending frames still matches the preview, but the token was consumed.
        replay = self.app.client.post("/api/run-all", json={**self.context, "token": token})
        self.assertIn(replay.status_code, (400, 409))
        self.assertEqual(self.send.call_count, 1)

    def test_changed_source_invalidates_confirmation_before_any_request(self):
        token = self.preview(pending=3)
        Image.new("RGB", (19, 14)).save(self.images / "nested" / "c.png")
        response = self.app.client.post("/api/run-all", json={**self.context, "token": token})
        self.assertEqual(response.status_code, 409)
        self.send.assert_not_called()

    def test_stop_finishes_only_in_flight_frame_and_blocks_overlapping_runs(self):
        first, *rest = self.project["frames"]
        entered, release = Event(), Event()

        def hold(request):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release in-flight request")
            return self.response(first)

        self.send.side_effect = hold
        token = self.preview(pending=3)
        job = self.start(token)
        try:
            self.assertTrue(entered.wait(3))
            other_client = create_app().test_client()
            other = other_client.post("/api/open", json={"image_dir": str(self.images)}).get_json()["project"]
            overlap = other_client.post("/api/run", json={
                "project_id": other["id"], "config_id": other["config_id"], "frame_id": first["id"],
            })
            self.assertEqual(overlap.status_code, 409)
            self.edit(first, 12)
            for url, body in (("/api/run", {**self.context, "frame_id": first["id"]}),
                              ("/api/run-all", {**self.context, "token": token}),
                              ("/api/run-all/stop", {"project_id": self.project["id"], "job_id": "stale"})):
                self.assertEqual(self.app.client.post(url, json=body).status_code, 409)
            stopping = self.app.post("/api/run-all/stop", {"project_id": self.project["id"], "job_id": job["id"]})
            self.assertTrue(stopping["job"]["stopping"])
        finally:
            release.set()
        stopped = self.app.wait_job()["job"]
        self.assertEqual((stopped["stopped"], stopped["done"], stopped["total"]), (True, 1, 3))
        self.assertEqual(self.app.frame(self.project, first["id"])["points"]["nose"]["x"], 12)
        self.assertEqual(self.send.call_count, 1)
        self.send.side_effect = [self.response(frame) for frame in rest]
        self.finish(self.preview(pending=2), 2)
        self.assertEqual(self.send.call_count, 3)

    def test_partial_failure_saves_progress_and_paid_attempt_before_restart(self):
        first, second, third = self.project["frames"]
        self.send.side_effect = [self.response(first), self.response(second, "length")]
        self.start(self.preview(pending=3))
        failed = self.app.wait_job()
        job = failed["job"]
        self.assertIsNotNone(job["error"])
        self.assertEqual((job["frame_id"], job["done"], job["total"]), (second["id"], 1, 3))
        self.assertEqual(Decimal(failed["project"]["costs"]["total_usd"]), Decimal("0.002"))
        self.assertFalse(self.app.frame(self.project, third["id"])["annotated"])

        self.app.client = create_app(demo_dir=self.app.demo_dir).test_client()
        self.open_folder()
        self.send.side_effect = [self.response(second), self.response(third)]
        recovered = self.finish(self.preview(pending=2), 2)
        self.assertEqual(recovered["counts"]["all"], 3)
        self.assertEqual(self.send.call_count, 4)
        self.assertEqual(Decimal(recovered["costs"]["total_usd"]), Decimal("0.004"))

    def test_video_batch_only_sends_selected_source_frames(self):
        movie = self.app.parent / "mouse.mov"
        write_video(movie, count=8)
        info = self.app.post("/api/video/inspect", {"path": str(movie)})
        video = self.app.post("/api/video/open", {
            "path": str(movie), "source_id": info["source_id"], "method": "exact", "indices": [1, 6],
        })["project"]
        self.configure(video, self.project["config"])
        frames = self.project["frames"]
        self.assertEqual([frame["source_frame_idx"] for frame in frames], [1, 6])
        self.send.side_effect = [self.response(frame) for frame in frames]
        self.send.assert_not_called()
        self.finish(self.preview(pending=2), 2)
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual([self.app.frame(self.project, frame["id"])["points"]["nose"]["x"] for frame in frames], [2, 2])
