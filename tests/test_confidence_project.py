"""Verify confidence belongs to a model draft and to its original point positions."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import sleap_io as sio
from PIL import Image

import test_project
from test_project_compat import make_old_project


class ConfidenceProjectTests(unittest.TestCase):
    def setUp(self):
        self.api = test_project.ProjectTest()
        self.api.setUp()
        self.addCleanup(self.api.doCleanups)
        self.images = self.api.parent / "images"
        make_old_project(self.images)
        Image.new("RGB", (24, 12)).save(self.images / "another.png")
        self.open_folder()

    def open_folder(self):
        self.project = self.api.post("/api/open", {"image_dir": str(self.images)})["project"]

    def configure(self, **settings):
        self.project = self.api.post("/api/settings", {
            "project_id": self.project["id"], "config_id": self.project["config_id"],
            "config": {**self.project["config"], **settings},
        })["project"]

    @staticmethod
    def response(filename):
        return json.dumps({"image": filename, "instance_id": "animal_1", "keypoints": {
            "nose": {"x": 2, "y": 3, "visibility": "visible", "confidence": 0},
            "ear": {"x": 4, "y": 5, "visibility": "visible", "confidence": 0.84},
        }}), {}

    def test_confidence_selects_a_new_recipe_for_single_frame_and_batch(self):
        original = self.project
        first, legacy = self.project["frames"]
        ident = legacy["id"]
        self.configure(report_confidence=False)
        self.assertEqual(self.project["config_id"], original["config_id"])
        self.assertTrue(self.api.frame(self.project, ident)["model_current"])
        invalid = self.api.client.post("/api/settings", json={
            "project_id": self.project["id"], "config": {**self.project["config"], "report_confidence": "yes"},
        })
        self.assertEqual(invalid.status_code, 400)

        self.configure(report_confidence=True)
        self.assertFalse(self.api.frame(self.project, ident)["model_current"])
        self.assertNotIn("confidence", self.api.frame(self.project, ident)["points"]["ear"])
        with patch("keypoint_draft.providers.infer", side_effect=[
            self.response(legacy["name"]), self.response(first["name"]),
        ]) as infer:
            self.assertIsNone(self.api.run_job(self.project, ident)["job"]["error"])
            scores = self.api.frame(self.project, ident)["points"]
            self.assertEqual([scores[k]["confidence"] for k in ("nose", "ear")], [0, 0.84])
            context = {"project_id": self.project["id"], "config_id": self.project["config_id"]}
            preview = self.api.post("/api/run-all/preview", context)
            self.assertEqual(preview["pending"], 1)
            self.api.post("/api/run-all", {**context, "token": preview["token"]})
            self.assertIsNone(self.api.wait_job()["job"]["error"])
            self.assertEqual(self.api.frame(self.project, first["id"])["points"], scores)
            self.assertEqual(self.api.post("/api/run-all/preview", context)["pending"], 0)
            self.assertEqual(infer.call_count, 2)
            for call in infer.call_args_list:
                self.assertIn("confidence", call.kwargs["prompt"].lower())
            self.open_folder()
            self.assertTrue(self.project["config"]["report_confidence"])
            self.assertEqual(self.api.frame(self.project, ident)["points"], scores)
            # Reconfiguring keeps draft positions but hides scores until the recipe matches again.
            self.configure(prompt="Locate the other landmarks.")
            self.assertNotIn("confidence", self.api.frame(self.project, ident)["points"]["ear"])
            self.configure(prompt=original["config"]["prompt"], report_confidence=False)
            self.assertEqual(self.project["config_id"], original["config_id"])
            self.assertNotIn("confidence", self.api.frame(self.project, ident)["points"]["ear"])
            self.configure(report_confidence=True)
            self.assertEqual(self.api.frame(self.project, ident)["points"], scores)
            self.assertEqual(infer.call_count, 2)

    def test_human_positions_and_restored_points_are_unscored(self):
        self.configure(report_confidence=True)
        ident = self.project["frames"][0]["id"]
        with patch("keypoint_draft.providers.infer", return_value=self.response("another.png")):
            self.assertIsNone(self.api.run_job(self.project, ident)["job"]["error"])

        def edit(point):
            return self.api.post(f"/api/frame/{ident}", {
                "project_id": self.project["id"], "revision": self.api.frame(self.project, ident)["revision"],
                "points": {"ear": point},
            })

        hidden = edit({"x": None, "y": None, "visibility": "invisible"})
        self.assertNotIn("confidence", hidden["points"]["ear"])
        self.assertNotIn("confidence", hidden["removed_points"]["ear"])
        self.assertNotIn("confidence", edit(hidden["removed_points"]["ear"])["points"]["ear"])
        moved = edit({"x": 11, "y": 5, "visibility": "visible", "confidence": 1})
        self.assertNotIn("confidence", moved["points"]["ear"])
        self.open_folder()
        self.assertEqual(self.api.frame(self.project, ident)["points"], moved["points"])
        self.assertEqual(moved["points"]["nose"]["confidence"], 0)

        export = {"project_id": self.project["id"], "scope": "all"}
        slp = self.api.post("/api/export", {**export, "format": "sleap"})
        self.assertEqual(sio.load_slp(slp["path"])[0].user_instances[0].numpy().tolist(), [[2, 3], [11, 5]])
        dlc = self.api.post("/api/export", {**export, "format": "deeplabcut"})
        table = pd.read_hdf(next(Path(dlc["path"]).parent.rglob("*.h5")))
        self.assertEqual(set(table.columns.get_level_values("coords")), {"x", "y"})
        self.assertEqual(table.iloc[0].tolist(), [2, 3, 11, 5])
