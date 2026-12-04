"""Exercise the project's occlusion setting from Setup through frame edits."""

import json
import unittest
from unittest.mock import patch

from PIL import Image

import test_project
from test_project_compat import make_old_project


def response(ear):
    body = {"image": "old.png", "instance_id": "animal_1", "keypoints": {
        "nose": {"x": 1, "y": 1, "visibility": "visible"}, "ear": ear,
    }}
    return json.dumps(body), {}


class OcclusionProjectTests(unittest.TestCase):
    def setUp(self):
        self.api = test_project.ProjectTest()
        self.addCleanup(self.api.doCleanups)
        self.api.setUp()
        self.images = self.api.parent / "images"
        make_old_project(self.images)
        Image.new("RGB", (24, 12)).save(self.images / "another.png")

    def configure(self, project, enabled):
        return self.api.post("/api/settings", {
            "project_id": project["id"], "config_id": project["config_id"],
            "config": {**project["config"], "estimate_occluded": enabled},
        })["project"]

    def test_policy_applies_on_explicit_run_and_estimated_corrections_survive(self):
        estimated = {"x": 7, "y": 8, "visibility": "occluded"}
        missing = {"x": None, "y": None, "visibility": "occluded"}
        open_folder = {"image_dir": str(self.images)}
        with patch("keypoint_draft.providers.infer", side_effect=[response(estimated), response(missing)]) as infer:
            legacy = self.api.post("/api/open", open_folder)["project"]
            other, selected = legacy["frames"]
            self.assertEqual(selected["name"], "old.png")
            ident = selected["id"]
            url = f"/api/frame/{ident}"
            frame = self.api.frame(legacy, ident)
            self.assertTrue(frame["model_current"])
            self.assertTrue(frame["reviewed"])
            self.assertEqual(frame["points"]["nose"]["x"], 9)
            self.assertNotIn("estimate_occluded", legacy["config"])
            off = self.configure(legacy, False)
            self.assertEqual(off["config_id"], legacy["config_id"])
            self.assertIsNone(self.api.run_job(off, ident)["job"]["error"])
            frame = self.api.frame(off, ident)
            self.assertEqual(frame["points"]["nose"], {"x": 1, "y": 2, "visibility": "visible", "valid": True})
            self.assertFalse(frame["reviewed"])
            infer.assert_not_called()

            on = self.configure(off, True)
            self.assertTrue(on["config"]["estimate_occluded"])
            self.assertFalse(self.api.frame(on, ident)["model_current"])
            self.assertEqual(self.api.frame(on, ident)["points"], frame["points"])
            infer.assert_not_called()
            self.assertIsNone(self.api.run_job(on, ident)["job"]["error"])
            self.assertIn("keeping its visibility occluded", infer.call_args.kwargs["prompt"])
            frame = self.api.frame(on, ident)
            self.assertTrue(frame["model_current"])
            self.assertFalse(frame["reviewed"])
            self.assertEqual(frame["points"]["ear"], {**estimated, "valid": True})
            self.assertEqual(frame["points"]["nose"]["x"], 1)

            moved = {**estimated, "x": 20.5, "y": 3.25}
            edit = {"project_id": on["id"], "revision": frame["revision"]}
            for invalid in ({**moved, "x": None}, {**moved, "y": 12}, {**moved, "visibility": "invisible"}):
                with self.subTest(invalid=invalid):
                    rejected = self.api.client.post(url, json={**edit, "points": {"ear": invalid}})
                    self.assertEqual(rejected.status_code, 400)
                    self.assertEqual(self.api.frame(on, ident), frame)
            saved = self.api.post(url, {**edit, "points": {"ear": moved}, "reviewed": True})
            self.assertEqual(saved["points"]["ear"], {**moved, "valid": True})
            self.assertTrue(saved["reviewed"])

            off = self.configure(on, False)
            self.assertEqual(off["config_id"], legacy["config_id"])
            self.assertFalse(self.api.frame(off, ident)["model_current"])
            self.assertTrue(self.api.frame(off, ident)["reviewed"])
            self.assertEqual(infer.call_count, 1)
            self.assertIsNone(self.api.run_job(off, ident)["job"]["error"])
            self.assertIn("null x and y unless visible", infer.call_args.kwargs["prompt"])
            self.assertEqual(infer.call_count, 2)
            self.assertTrue(all('image="old.png"' in call.kwargs["prompt"] for call in infer.call_args_list))
            reopened = self.api.post("/api/open", open_folder)["project"]
            frame = self.api.frame(reopened, ident)
            self.assertTrue(frame["model_current"])
            self.assertEqual(frame["points"], saved["points"])
            self.assertFalse(self.api.frame(reopened, other["id"])["annotated"])
            hidden = {**missing, "visibility": "invisible"}
            cleared = self.api.post(url, {"project_id": reopened["id"], "revision": frame["revision"],
                                          "points": {"ear": hidden}})
            self.assertEqual(cleared["points"]["ear"], {**hidden, "valid": True})
            self.assertEqual(infer.call_count, 2)


if __name__ == "__main__":
    unittest.main()
