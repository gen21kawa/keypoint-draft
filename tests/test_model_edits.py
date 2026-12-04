"""Check how an explicit inference run replaces earlier edits on the selected frame."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sleap_io as sio

from keypoint_draft.project import Conflict, Project
from keypoint_draft.schema import empty_point
from test_project_compat import make_old_project, visible


class ModelEditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.images = Path(temp.name) / "images"
        make_old_project(self.images)
        self.project = Project(self.images)
        self.config = self.project.state()["config"]

    def edit(self, points):
        return self.project.edit(1, {"points": points, "revision": self.project.frame(1)["revision"]})

    def record(self, points):
        return {"image": "old.png", "width": 24, "height": 12,
                "instances": [{"id": "animal_1", "keypoints": points}]}

    def test_cached_run_replaces_legacy_edit_then_noops_and_exports(self):
        prior = self.project.frame(1)
        self.assertTrue(prior["reviewed"])
        self.assertEqual(prior["points"]["nose"], visible(9, 5))
        self.project.submit(1, None, self.config, replace_edits_through=prior["revision"])
        after = self.project.frame(1)
        self.assertEqual(after["points"]["nose"], visible(1, 2))
        self.assertFalse(after["reviewed"])
        with self.project.transaction() as db:
            saved = db.execute("SELECT last_replaced_edit FROM point_changes WHERE name='nose'").fetchone()
            self.assertEqual(json.loads(saved[0]), prior["points"]["nose"])
        accepted = self.project.edit(1, {"revision": after["revision"], "reviewed": True})
        self.project.submit(1, None, self.config, replace_edits_through=accepted["revision"])
        self.assertEqual(self.project.frame(1), accepted)
        reopened = Project(self.images)
        self.assertEqual(reopened.frame(1)["points"], accepted["points"])
        exported = reopened.export("sleap", "reviewed", expected_count=1)
        instance = sio.load_slp(exported["path"])[0].user_instances[0]
        np.testing.assert_equal(instance.numpy(), [[1, 2], [3, 4]])

    def test_concurrent_edits_survive_even_when_moved_back_to_original_position(self):
        config = self.project.configure({**self.config, "prompt": "Place paws carefully"})
        start = self.edit({"ear": visible(9, 8)})
        self.edit({"ear": visible(12, 5)})
        self.edit({"ear": visible(9, 8)})
        new_draft = {"nose": visible(4, 7), "ear": visible(2, 6)}
        self.project.submit(1, self.record(new_draft), config, replace_edits_through=start["revision"])
        finished = self.project.frame(1)
        self.assertEqual(finished["points"], {"nose": visible(4, 7), "ear": visible(9, 8)})
        self.assertTrue(finished["model_current"])
        self.project.submit(1, None, config, replace_edits_through=finished["revision"])
        self.assertEqual(self.project.frame(1)["points"], new_draft)

    def test_removed_position_survives_reopen_and_is_excluded_from_exports(self):
        prior = {"x": 10.5, "y": 4, "visibility": "occluded"}
        self.edit({"ear": prior})
        missing = {"x": None, "y": None, "visibility": "invisible"}
        cleared = self.edit({"ear": missing})
        self.assertEqual(cleared["points"]["ear"], {**missing, "valid": True})
        self.assertEqual(self.edit({"ear": missing})["removed_points"], {"ear": prior})
        self.project = Project(self.images)
        self.assertEqual(self.project.frame(1)["removed_points"], {"ear": prior})
        exported = self.project.export("sleap", "all")
        instance = sio.load_slp(exported["path"])[0].user_instances[0]
        self.assertTrue(np.isnan(instance.numpy(invisible_as_nan=False)[1]).all())
        restored = self.edit({"ear": prior})
        self.assertEqual(restored["points"]["ear"], {**prior, "valid": True})
        self.assertEqual(restored["removed_points"], {})
        cleared = self.edit({"ear": missing})
        self.project.submit(1, None, self.config, replace_edits_through=cleared["revision"])
        self.assertEqual(self.project.frame(1)["removed_points"], {})

    def test_invalid_or_unplaced_estimates_and_unsolicited_submissions_preserve_manual_edits(self):
        original = self.edit({"ear": visible(10, 4)})["points"]
        config = self.project.configure({**self.config, "prompt": "A fresh model run"})
        incomplete = {"nose": empty_point("invalid_response"),
                      "ear": {"x": None, "y": None, "visibility": "occluded", "valid": True}}
        before = self.project.frame(1)
        with self.assertRaises(Conflict):
            self.project.submit(1, None, config, replace_edits_through=before["revision"])
        with self.assertRaises(ValueError):
            self.project.submit(1, self.record({"nose": visible(999, 0)}), config,
                                replace_edits_through=before["revision"])
        self.assertEqual(self.project.frame(1), before)
        self.project.submit(1, self.record(incomplete), config, replace_edits_through=before["revision"])
        self.assertEqual(self.project.frame(1)["points"], original)
        newer = self.project.configure({**config, "prompt": "Another recipe"})
        self.project.submit(1, self.record({"nose": visible(3, 5), "ear": visible(2, 4)}), newer)
        self.assertEqual(self.project.frame(1)["points"], original)
        self.assertTrue(self.project.frame(1)["model_current"])
