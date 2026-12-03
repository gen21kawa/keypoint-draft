"""Model, cache and native label semantics for hidden landmarks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import sleap_io as sio
from PIL import Image

from keypoint_draft.annotate import Annotator
from keypoint_draft.schema import Labels, normalize_point


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "mouse.png"
        Image.new("RGB", (21, 11)).save(self.image)
        self.annotator = Annotator("test-model", max_side=10, cache_dir=self.root / "cache")
        self.points = {
            "snout": {"x": 4, "y": 3, "visibility": "visible"},
            "left_paw": {"x": 4, "y": 3, "visibility": "occluded"},
            "right_paw": {"x": None, "y": None, "visibility": "occluded"},
            "tail": {"x": None, "y": None, "visibility": "invisible"},
        }
        self.response = (json.dumps({"image": self.image.name, "instance_id": "animal_1",
                                     "keypoints": self.points}), {})

    def run_annotation(self, **options):
        return self.annotator.annotate(self.image, "mouse", list(self.points), **options)

    def test_prompt_switch_uses_current_policy_and_reuses_matching_cache(self):
        with patch("keypoint_draft.providers.infer", return_value=self.response) as infer:
            off = self.run_annotation().records[0]
            self.assertIn("null x and y unless visible", infer.call_args.kwargs["prompt"])
            paw = off["instances"][0]["keypoints"]["left_paw"]
            self.assertFalse(paw["valid"])
            self.assertIsNone(paw["x"])

            on = self.run_annotation(estimate_occluded=True).records[0]
            self.assertIn("keeping its visibility occluded", infer.call_args.kwargs["prompt"])
            self.assertTrue(on["metadata"]["estimate_occluded"])
            self.assertEqual(on["metadata"]["status"], "ok")
            points = on["instances"][0]["keypoints"]
            self.assertEqual(points["left_paw"]["visibility"], "occluded")
            self.assertEqual(points["left_paw"]["x"], 4.5 * 21 / 10 - 0.5)
            self.assertEqual(points["left_paw"]["y"], 3.5 * 11 / 5 - 0.5)
            self.assertIsNone(points["right_paw"]["x"])
            self.assertIsNone(points["tail"]["x"])
            self.assertEqual(self.run_annotation(estimate_occluded=False).records[0], off)
            self.assertEqual(self.run_annotation(estimate_occluded=True).records[0], on)
            self.assertEqual(infer.call_count, 2)

    def test_only_complete_in_bounds_visible_or_estimated_coordinates_allowed(self):
        transform = {"coordinates": "pixels", "crop": (0, 0, 21, 11), "sent_size": (21, 11)}
        for vis, x, y in (("visible", None, None), ("occluded", None, 5), ("occluded", 5, None),
                          ("occluded", 21, 0), ("occluded", 0, -1), ("invisible", 1, 5), ("unknown", 1, 5)):
            with self.subTest(visibility=vis, x=x, y=y):
                point = {"x": x, "y": y, "visibility": vis}
                self.assertFalse(normalize_point(point, transform, estimate_occluded=True)["valid"])
                with self.assertRaises(ValueError):
                    Labels([{"image": self.image.name, "width": 21, "height": 11,
                             "instances": [{"id": "target", "keypoints": {"paw": point}}]}], self.root)

    def test_estimated_and_missing_labels_roundtrip_both_exports(self):
        with patch("keypoint_draft.providers.infer", return_value=self.response):
            labels = self.run_annotation(estimate_occluded=True)
        points = labels.records[0]["instances"][0]["keypoints"]
        expected = [points["left_paw"]["x"], points["left_paw"]["y"]]

        slp = sio.load_slp(str(labels.export_sleap(self.root / "test.slp")))
        instance = slp[0].user_instances[0]
        np.testing.assert_allclose(instance.numpy(invisible_as_nan=False)[1], expected)
        self.assertEqual(instance.points["visible"].tolist(), [True, False, False, False])
        self.assertTrue(np.isnan(instance.numpy(invisible_as_nan=False)[2:]).all())

        config = labels.export_deeplabcut(self.root / "dlc")
        table = pd.read_hdf(next(config.parent.glob("labeled-data/*/CollectedData_*.h5")))
        row = table.iloc[0]["keypoint_draft"]
        np.testing.assert_allclose(row["left_paw"].values, expected)
        self.assertTrue(row["right_paw"].isna().all())
        self.assertTrue(row["tail"].isna().all())


if __name__ == "__main__":
    unittest.main()
