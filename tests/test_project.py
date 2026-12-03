"""Exercise the local editor API, resumed inference, saved reviews, and native export."""

import json
import os
import tempfile
import time
import unittest
from threading import Event
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from keypoint_draft.providers import ProviderError
from keypoint_draft.server import create_app


@dataclass
class StubLabels:
    records: list


class ProjectTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.demo_dir = self.parent / "demo"
        self.client = create_app(demo_dir=self.demo_dir).test_client()

    def post(self, route, body):
        response = self.client.post(route, json=body)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def project(self):
        return self.post("/api/demo", {})["project"]

    def frame(self, project, frame_id=None):
        ident = frame_id or project["frames"][0]["id"]
        resp = self.client.get(f"/api/frame/{ident}", query_string={"project_id": project["id"]})
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()

    def run_job(self, project, mode):
        self.post("/api/run", {"project_id": project["id"], "mode": mode})
        for _ in range(500):
            state = self.client.get("/api/state").get_json()
            if not state["job"]["running"]:
                return state
            time.sleep(.01)
        self.fail("Worker did not finish")

    def test_offline_edits_roundtrip_through_reopen_and_both_exports(self):
        import numpy as np
        import pandas as pd
        import sleap_io as sio

        project = self.project()
        self.assertEqual(project["counts"], {"all": 4, "reviewed": 0})
        self.assertEqual(sum(f["needs_attention"] for f in project["frames"]), 1)
        frame = self.frame(project)
        body = {"project_id": project["id"], "revision": frame["revision"], "reviewed": True, "points": {
            "nose": {"x": 255, "y": 0, "visibility": "visible"},
            "tail_tip": {"x": None, "y": None, "visibility": "invisible"}}}
        edited = self.post("/api/frame/" + str(frame["id"]), body)
        self.assertTrue(edited["reviewed"])
        self.assertEqual(self.client.post("/api/frame/" + str(frame["id"]), json=body).status_code, 409)
        self.client = create_app(demo_dir=self.demo_dir).test_client()
        reopened = self.post("/api/open", {"image_dir": project["image_dir"]})["project"]
        self.assertEqual(reopened["counts"], {"all": 4, "reviewed": 1})
        self.assertEqual(self.frame(reopened)["points"], edited["points"])
        export = {"project_id": reopened["id"], "scope": "reviewed"}
        self.assertEqual(self.client.post("/api/export", json=dict(export, format="sleap", expected_count=0)).status_code, 409)
        sleap = self.post("/api/export", dict(export, format="sleap"))
        self.assertEqual(sleap["count"], 1)
        slp = sio.load_slp(sleap["path"])
        points = slp.labeled_frames[0].instances[0].numpy()
        np.testing.assert_equal(points[0], [255, 0])
        self.assertTrue(np.isnan(points[2]).all())
        dlc = self.post("/api/export", dict(export, format="deeplabcut"))
        table = pd.read_hdf(next(Path(dlc["path"]).parent.rglob("*.h5")))
        self.assertEqual(table.iloc[0][("keypoint_draft", "nose", "x")], 255)
        self.assertTrue(np.isnan(table.iloc[0][("keypoint_draft", "tail_tip", "y")]))

    def test_trials_resume_and_new_prompt_preserves_edits(self):
        images = self.parent / "images"
        images.mkdir()
        for n in range(3):
            Image.new("RGB", (30, 10)).save(images / f"{n}.png")
        project = self.post("/api/open", {"image_dir": str(images)})["project"]
        secret = "test-secret-credential"
        config = project["config"]
        self.post("/api/settings", {"project_id": project["id"], "config": config, "api_key": secret})
        calls = []
        def predict(engine, paths, *, animal, keypoints, instructions, image_root):
            self.assertEqual(engine.api_key, secret)
            calls.append((paths[0].name, instructions))
            if len(calls) == 2:
                raise ProviderError("Simulated connection error")
            points = {name: {"x": 1, "y": 1, "visibility": "visible", "valid": True} for name in keypoints}
            return StubLabels([{"image": paths[0].name, "width": 30, "height": 10,
                                "instances": [{"id": "animal_1", "keypoints": points}]}])

        with patch("keypoint_draft.server.Annotator.annotate", predict):
            self.assertEqual(self.run_job(project, "one")["project"]["counts"]["all"], 1)
            frame = self.frame(project)
            self.post("/api/frame/" + str(frame["id"]), {
                "project_id": project["id"], "revision": frame["revision"],
                "points": {"nose": {"x": 29, "y": 9, "visibility": "visible"}}, "reviewed": True})
            self.assertIn("connection error", self.run_job(project, "all")["job"]["error"])
            self.assertEqual(self.run_job(project, "all")["project"]["counts"], {"all": 3, "reviewed": 1})
            self.assertEqual([name for name, _ in calls], ["0.png", "1.png", "1.png", "2.png"])
            config["prompt"] += " Focus on the left mouse."
            refreshed = self.post("/api/settings", {"project_id": project["id"], "config": config})["project"]
            self.assertEqual(refreshed["counts"], {"all": 0, "reviewed": 0})
            self.assertEqual(self.client.post("/api/run", json={
                "project_id": project["id"], "config_id": project["config_id"], "mode": "all"}).status_code, 409)
            self.assertIsNone(self.run_job(project, "one")["job"]["error"])
            self.assertEqual(calls[-1], ("0.png", config["prompt"]))
            self.assertEqual(self.frame(project)["points"]["nose"]["x"], 29)
            original_target = config["target"]
            config["target"] = "another animal"
            self.post("/api/settings", {"project_id": project["id"], "config": config})
            self.assertIsNone(self.run_job(project, "one")["job"]["error"])
            self.assertEqual(self.frame(project)["points"]["nose"]["x"], 1)
            config["target"] = original_target
            self.post("/api/settings", {"project_id": project["id"], "config": config})
            self.assertIsNone(self.run_job(project, "one")["job"]["error"])
            self.assertEqual(self.frame(project)["points"]["nose"]["x"], 29)
        self.assertNotIn(secret, json.dumps(self.client.get("/api/state").get_json()))
        for file in Path(project["project_dir"]).rglob("*"):
            if file.is_file():
                self.assertNotIn(secret.encode(), file.read_bytes())

    def test_bounds_stale_source_and_safe_endpoint_access(self):
        project = self.project()
        frame = self.frame(project)
        route = "/api/frame/" + str(frame["id"])
        body = {"project_id": project["id"], "revision": frame["revision"], "points": {
            "nose": {"x": frame["width"], "y": 0, "visibility": "visible"}}}
        self.assertEqual(self.client.post(route, json=body).status_code, 400)
        self.assertEqual(self.frame(project)["revision"], frame["revision"])
        self.assertEqual(self.client.get("/api/state", headers={"Host": "attacker.example"}).status_code, 403)
        self.assertEqual(self.client.post("/api/demo", json={}, headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertEqual(self.client.post("/api/demo", data="untrusted form").status_code, 415)
        self.assertEqual(self.client.get(frame["image_url"], headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        with (Path(project["image_dir"]) / frame["name"]).open("ab") as image:
            image.write(b"source changed")
        self.assertEqual(self.client.get(frame["image_url"]).status_code, 409)
        reopened = self.post("/api/open", {"image_dir": project["image_dir"]})["project"]
        self.assertFalse(self.frame(reopened)["annotated"])
        self.assertEqual(self.client.get(f"{route}?project_id={project['id']}").status_code, 409)

    def test_timestamp_change_preserves_edits_and_changed_bytes_invalidate_them(self):
        project = self.project()
        frame = self.frame(project)
        image = Path(project["image_dir"]) / frame["name"]
        source = image.read_bytes()
        self.post("/api/frame/" + str(frame["id"]), {
            "project_id": project["id"], "revision": frame["revision"],
            "points": {"nose": {"x": 20, "y": 15, "visibility": "visible"}}, "reviewed": True})
        # On copies from a camera or an external drive, timestamps can change independently of pixels.
        times = (image.stat().st_atime_ns, image.stat().st_mtime_ns + 10_000_000)
        os.utime(image, ns=times)
        reopened = self.project()
        self.assertTrue(self.frame(reopened)["reviewed"])
        self.assertEqual(self.frame(reopened)["points"]["nose"]["x"], 20)
        altered = bytearray(source)
        altered[-1] ^= 1
        image.write_bytes(altered)
        os.utime(image, ns=times)
        self.assertFalse(self.frame(self.project())["annotated"])
        image.write_bytes(source)
        self.assertEqual(self.frame(self.project())["points"]["nose"]["x"], 20)

    def test_edit_completed_frame_during_batch(self):
        project = self.project()
        config = project["config"]
        config["prompt"] += " Check the tail."
        self.post("/api/settings", {"project_id": project["id"], "config": config})
        self.run_job(project, "one")
        frame = self.frame(project)
        from keypoint_draft.annotate import Annotator

        annotate = Annotator.annotate
        fetching, release = Event(), Event()
        def slow(engine, *args, **kwargs):
            fetching.set()
            release.wait(timeout=5)
            return annotate(engine, *args, **kwargs)

        with patch("keypoint_draft.server.Annotator.annotate", slow):
            self.post("/api/run", {"project_id": project["id"], "mode": "all"})
            try:
                self.assertTrue(fetching.wait(timeout=3))
                self.post("/api/frame/" + str(frame["id"]), {
                    "project_id": project["id"], "revision": frame["revision"], "reviewed": True})
                self.assertEqual(self.client.post("/api/demo", json={}).status_code, 409)
            finally:
                release.set()
            for _ in range(500):
                state = self.client.get("/api/state").get_json()
                if not state["job"]["running"]:
                    break
                time.sleep(.01)
            self.assertFalse(state["job"]["running"])
            self.assertEqual(state["project"]["counts"], {"all": 4, "reviewed": 1})


if __name__ == "__main__":
    unittest.main()
