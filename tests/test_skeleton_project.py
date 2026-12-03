"""Exercise skeleton upload, persistence and export through the local editor API."""

import unittest
from pathlib import Path
from unittest.mock import patch

import sleap_io as sio
import yaml

import test_project
from keypoint_draft.server import create_app
from keypoint_draft.skeleton import max_skeleton_bytes


class SkeletonProjectTests(unittest.TestCase):
    def setUp(self):
        self.app = test_project.ProjectTest()
        self.addCleanup(self.app.doCleanups)
        self.app.setUp()
        self.original = self.app.project()

    def upload(self, filename, data):
        return self.app.client.post(
            "/api/skeleton", query_string={"name": filename}, data=data,
            content_type="application/octet-stream",
        )

    def test_cached_annotations_survive_adding_skeleton_edges_and_reopening(self):
        project = self.original
        first = self.app.frame(project)
        self.assertTrue(first["model_current"])
        self.assertTrue(first["annotated"])
        edges = [["tail_tip", "tail_base"], ["tail_base", "nose"]]
        names = [p["name"] for p in project["config"]["keypoints"]]
        upload = self.upload("config.yaml", yaml.safe_dump({"bodyparts": names, "skeleton": edges}).encode())
        self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
        imported = upload.get_json()
        self.assertEqual(imported["edges"], edges)
        self.assertEqual([p["name"] for p in imported["keypoints"]], names)
        active = self.app.client.get("/api/state").get_json()["project"]
        self.assertEqual(active, project)

        updated = self.app.post("/api/settings", {
            "project_id": project["id"], "config_id": project["config_id"],
            "config": {**project["config"], "edges": imported["edges"]},
        })["project"]
        self.assertNotEqual(updated["config_id"], project["config_id"])
        self.app.client = create_app(demo_dir=self.app.demo_dir).test_client()
        reopened = self.app.post("/api/open", {"image_dir": project["image_dir"]})["project"]
        self.assertEqual(reopened["config"], updated["config"])
        self.assertEqual(reopened["counts"], project["counts"])
        restored_frame = self.app.frame(reopened)
        self.assertTrue(restored_frame["model_current"])
        self.assertEqual(restored_frame["points"], first["points"])
        with patch("keypoint_draft.server.Annotator.annotate") as predict:
            state = self.app.run_job(reopened, first["id"])
            self.assertIsNone(state["job"]["error"])
            predict.assert_not_called()

        request = {"project_id": reopened["id"], "scope": "all", "expected_count": project["counts"]["all"]}
        slp = self.app.post("/api/export", {**request, "format": "sleap"})
        skeleton = sio.load_slp(slp["path"]).skeleton
        self.assertEqual(skeleton.node_names, names)
        self.assertEqual(skeleton.edge_names, [tuple(pair) for pair in edges])
        dlc = self.app.post("/api/export", {**request, "format": "deeplabcut"})
        config = yaml.safe_load(Path(dlc["path"]).read_text(encoding="utf-8"))
        self.assertEqual(config["bodyparts"], names)
        self.assertEqual(config["skeleton"], edges)

    def test_invalid_and_oversized_uploads_leave_active_project_untouched(self):
        response = self.upload("config.yaml", b"bodyparts: [nose]\nskeleton: [[nose, missing]]")
        self.assertEqual(response.status_code, 400)
        self.assertIn("edge", response.get_json()["error"])
        response = self.upload("mouse.json", bytes(max_skeleton_bytes("mouse.json") + 1))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.app.client.get("/api/state").get_json()["project"], self.original)
