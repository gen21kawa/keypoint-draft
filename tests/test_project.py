"""Exercise the local editor API, resumed inference, saved reviews, and native export."""

import json
import os
import tempfile
import time
import unittest
from io import BytesIO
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

    def run_job(self, project, frame_id, **options):
        self.post("/api/run", {"project_id": project["id"], "config_id": project["config_id"],
                               "frame_id": frame_id, **options})
        return self.wait_job()

    def wait_job(self):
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

    def test_new_demo_preserves_and_reopens_legacy_demo_edits(self):
        legacy_images = self.demo_dir / "frames"
        legacy_images.mkdir(parents=True)
        image = legacy_images / "mouse-1.png"
        Image.new("RGB", (256, 144)).save(image)
        legacy = self.post("/api/open", {"image_dir": str(legacy_images)})["project"]
        config = {**legacy["config"], "provider": "mock", "model": "demo",
                  "keypoints": [{"name": "nose", "definition": ""}]}
        self.post("/api/settings", {"project_id": legacy["id"], "config": config})
        frame = self.frame(legacy)
        saved = self.post(f"/api/frame/{frame['id']}", {
            "project_id": legacy["id"], "revision": frame["revision"], "reviewed": True,
            "points": {"nose": {"x": 19, "y": 22, "visibility": "visible"}}})

        current = self.project()
        self.assertNotEqual(current["image_dir"], legacy["image_dir"])
        self.assertGreater(self.frame(current)["width"], 256)
        reopened = self.post("/api/open", {"image_dir": str(legacy_images)})["project"]
        self.assertTrue(reopened["demo"])
        restored = self.frame(reopened)
        self.assertTrue(restored["reviewed"])
        self.assertEqual((restored["width"], restored["height"]), (256, 144))
        self.assertEqual(restored["points"], saved["points"])
        self.assertEqual([f["name"] for f in reopened["frames"]], [image.name])
        self.assertIsNone(self.run_job(reopened, restored["id"])["job"]["error"])
        nose = self.frame(reopened)["points"]["nose"]
        self.assertEqual((nose["x"], nose["y"]), (46, 72))

    def test_demo_model_recovers_original_landmarks_after_downsampling(self):
        project = self.project()
        frames = [self.frame(project, item["id"]) for item in project["frames"]]
        self.assertGreater(frames[0]["width"], 1024)
        project = self.post("/api/settings", {
            "project_id": project["id"], "config": {**project["config"], "report_confidence": True}})["project"]
        for frame in frames:
            with self.subTest(frame=frame["name"]):
                self.assertIsNone(self.run_job(project, frame["id"])["job"]["error"])
                predicted = self.frame(project, frame["id"])["points"]
                for name, point in frame["points"].items():
                    if point["x"] is not None:
                        self.assertAlmostEqual(predicted[name]["x"], point["x"])
                        self.assertAlmostEqual(predicted[name]["y"], point["y"])
                    self.assertGreater(predicted[name]["confidence"], 0)

    def test_run_model_updates_only_the_selected_frame_and_reuses_predictions(self):
        images = self.parent / "images"
        images.mkdir()
        for n in range(3):
            Image.new("RGB", (30, 10)).save(images / f"{n}.png")
        project = self.post("/api/open", {"image_dir": str(images)})["project"]
        first, second, third = [f["id"] for f in project["frames"]]
        secret = "test-secret-credential"
        config = project["config"]
        self.post("/api/settings", {"project_id": project["id"], "config": config, "api_key": secret})
        calls = []

        def predict(engine, paths, *, animal, keypoints, instructions, image_root, **options):
            self.assertEqual(engine.api_key, secret)
            self.assertEqual(len(paths), 1)
            calls.append((paths[0].name, instructions))
            if len(calls) == 2:
                raise ProviderError("Simulated connection error")
            points = {name: {"x": len(calls), "y": 1, "visibility": "visible", "valid": True} for name in keypoints}
            return StubLabels([{"image": paths[0].name, "width": 30, "height": 10,
                                "instances": [{"id": "animal_1", "keypoints": points}]}])

        with patch("keypoint_draft.server.Annotator.annotate", predict):
            base = {"project_id": project["id"], "config_id": project["config_id"]}
            for invalid in ({"mode": "all"}, {"mode": "all", "frame_id": first}, {}, {"frame_id": True},
                            {"frame_id": [first, second]}, {"frame_id": 999}):
                self.assertEqual(self.client.post("/api/run", json={**base, **invalid}).status_code, 400)
            self.assertEqual(self.client.post("/api/run", json={**base, "config_id": "stale", "frame_id": first}).status_code, 409)
            before = self.frame(project, second)
            correction = {"nose": {"x": 29, "y": 9, "visibility": "visible"}}
            edited = self.post(f"/api/frame/{second}", {
                "project_id": project["id"], "revision": before["revision"], "points": correction})
            stale = self.client.post("/api/run", json={**base, "frame_id": second, "revision": before["revision"]})
            self.assertEqual(stale.status_code, 409)
            self.assertEqual(self.frame(project, second), edited)
            self.assertEqual(calls, [])
            self.assertIsNone(self.run_job(project, second, revision=edited["revision"])["job"]["error"])
            fresh = self.frame(project, second)
            self.assertEqual(fresh["points"]["nose"]["x"], 1)
            self.assertFalse(self.frame(project, first)["annotated"])
            self.post(f"/api/frame/{second}", {"project_id": project["id"], "revision": fresh["revision"],
                                               "points": correction, "reviewed": True})
            self.assertIsNone(self.run_job(project, second)["job"]["error"])
            cached = self.frame(project, second)
            self.assertEqual(cached["points"], fresh["points"])
            self.assertFalse(cached["reviewed"])
            self.assertEqual(len(calls), 1)
            before_failure = self.post(f"/api/frame/{first}", {
                "project_id": project["id"], "revision": self.frame(project, first)["revision"],
                "points": correction, "reviewed": True})
            self.assertIn("connection error", self.run_job(project, first)["job"]["error"])
            self.assertEqual(self.frame(project, first), before_failure)
            self.assertFalse(self.frame(project, third)["annotated"])
            self.assertIsNone(self.run_job(project, first)["job"]["error"])
            self.assertEqual([name for name, _ in calls], ["1.png", "0.png", "0.png"])
            config["prompt"] += " Focus on the left mouse."
            updated = self.post("/api/settings", {"project_id": project["id"], "config": config})["project"]
            self.assertEqual(self.client.post("/api/run", json={**base, "frame_id": second}).status_code, 409)
            self.assertIsNone(self.run_job(updated, second)["job"]["error"])
            self.assertEqual(calls[-1], ("1.png", config["prompt"]))
            self.assertEqual(self.frame(updated, second)["points"]["nose"]["x"], 4)
            original_target = config["target"]
            config["target"] = "another animal"
            other = self.post("/api/settings", {"project_id": project["id"], "config": config})["project"]
            self.assertIsNone(self.run_job(other, second)["job"]["error"])
            self.assertEqual(self.frame(other, second)["points"]["nose"]["x"], 5)
            config["target"] = original_target
            restored = self.post("/api/settings", {"project_id": project["id"], "config": config})["project"]
            self.assertIsNone(self.run_job(restored, second)["job"]["error"])
            self.assertEqual(self.frame(restored, second)["points"]["nose"]["x"], 4)
        self.assertNotIn(secret, json.dumps(self.client.get("/api/state").get_json()))
        for file in Path(project["project_dir"]).rglob("*"):
            if file.is_file():
                self.assertNotIn(secret.encode(), file.read_bytes())

    def test_partial_prediction_preserves_manual_positions_in_export(self):
        import numpy as np
        import sleap_io as sio

        original = self.project()
        project = self.post("/api/settings", {
            "project_id": original["id"], "config": {**original["config"], "provider": "openai", "model": "test-vision"},
        })["project"]
        frame = self.frame(project)
        manual = {"nose": (4, 6), "tail_base": (123, 45), "tail_tip": (201, 11)}
        points = {name: {"x": x, "y": y, "visibility": "visible"} for name, (x, y) in manual.items()}
        self.post(f"/api/frame/{frame['id']}", {
            "project_id": project["id"], "revision": frame["revision"], "points": points})
        prediction = {"image": frame["name"], "instance_id": "animal_1", "keypoints": {
            "nose": {"x": 51, "y": 32, "visibility": "visible"},
            "tail_base": {"x": frame["width"] + 1, "y": 4, "visibility": "visible"},
            "tail_tip": {"x": None, "y": None, "visibility": "unknown"},
        }}
        with patch("keypoint_draft.providers.infer", return_value=(json.dumps(prediction), {})) as infer:
            self.assertIsNone(self.run_job(project, frame["id"])["job"]["error"])
            infer.assert_called_once()

        reopened = self.post("/api/open", {"image_dir": project["image_dir"]})["project"]
        saved = self.frame(reopened, frame["id"])
        with Image.open(BytesIO(infer.call_args.kwargs["image_bytes"])) as sent:
            nose = (51.5 * frame["width"] / sent.width - 0.5, 32.5 * frame["height"] / sent.height - 0.5)
        expected = [nose, manual["tail_base"], manual["tail_tip"]]
        self.assertEqual([(saved["points"][name]["x"], saved["points"][name]["y"]) for name in manual], expected)
        self.post(f"/api/frame/{frame['id']}", {
            "project_id": reopened["id"], "revision": saved["revision"], "reviewed": True})
        export = self.post("/api/export", {"project_id": reopened["id"], "format": "sleap", "scope": "reviewed"})
        labels = sio.load_slp(export["path"])
        np.testing.assert_equal(labels[0].user_instances[0].numpy(), expected)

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

    def test_edit_keypoints_while_a_model_request_is_running(self):
        project = self.project()
        config = project["config"]
        config["prompt"] += " Check the tail."
        project = self.post("/api/settings", {"project_id": project["id"], "config": config})["project"]
        frame = self.frame(project)
        other = project["frames"][1]["id"]
        initial = self.frame(project, other)
        placed = {"x": 20, "y": 15, "visibility": "visible"}
        before = self.post(f"/api/frame/{other}", {"project_id": project["id"], "revision": initial["revision"],
                                                   "points": {"nose": placed, "tail_base": placed}})
        moved = {"x": 201, "y": 33, "visibility": "visible"}
        from keypoint_draft.annotate import Annotator

        annotate = Annotator.annotate
        fetching, release = Event(), Event()
        def slow(engine, *args, **kwargs):
            fetching.set()
            release.wait(timeout=5)
            return annotate(engine, *args, **kwargs)

        with patch("keypoint_draft.server.Annotator.annotate", slow):
            self.post("/api/run", {"project_id": project["id"], "config_id": project["config_id"], "frame_id": other})
            try:
                self.assertTrue(fetching.wait(timeout=3))
                self.post(f"/api/frame/{other}", {"project_id": project["id"], "revision": before["revision"],
                                                  "points": {"nose": moved}})
                self.post("/api/frame/" + str(frame["id"]), {
                    "project_id": project["id"], "revision": frame["revision"], "reviewed": True})
                self.assertEqual(self.client.post("/api/demo", json={}).status_code, 409)
            finally:
                release.set()
            state = self.wait_job()
            self.assertIsNone(state["job"]["error"])
            self.assertEqual(state["project"]["counts"], {"all": 4, "reviewed": 1})
            result = self.frame(project, other)
            self.assertEqual(result["points"]["nose"], {**moved, "valid": True})
            self.assertEqual(result["points"]["tail_base"]["x"], initial["points"]["tail_base"]["x"])
            self.assertEqual(result["points"]["tail_base"]["y"], initial["points"]["tail_base"]["y"])


if __name__ == "__main__":
    unittest.main()
