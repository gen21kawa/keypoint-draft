"""Round-trips through the real optional format libraries, using generated images."""

import csv
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from keypoint_draft.export import export_deeplabcut, export_sleap


def installed(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


@unittest.skipUnless(installed("numpy"), "NumPy is required for export tests")
class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "images"
        self.inputs.mkdir()
        self.records = []
        for i in range(5):
            name = f"{i}.png"
            size = (65, 49) if i < 4 else (48, 57)
            image = Image.new("RGB", size, (203, 11 + i, 72))
            image.putpixel((12, 21), (1, 2, 251))
            image.save(self.inputs / name)
            self.records.append({
                "image": name, "width": size[0], "height": size[1],
                "instances": [{"id": "target", "keypoints": {
                    "nose": {"x": 12.5 + i, "y": 21.25, "visibility": "visible", "valid": True},
                    "tail": {"x": None, "y": None, "visibility": "occluded", "valid": True},
                    "paw": {"x": None, "y": None, "visibility": "unknown", "valid": False},
                }}],
            })

    @unittest.skipUnless(installed("pandas", "tables", "imageio_ffmpeg", "yaml"), "Install DLC export dependencies")
    def test_dlc_roundtrip(self):
        import numpy as np
        import pandas as pd
        import yaml
        from imageio_ffmpeg import get_ffmpeg_exe

        directory = self.root / "dlc"
        config = export_deeplabcut(self.records, self.inputs, directory, scorer="Robot", edges=[("nose", "tail")])
        cfg = yaml.safe_load(config.read_text())
        self.assertEqual(cfg["bodyparts"], ["nose", "tail", "paw"])
        self.assertEqual(cfg["skeleton"], [["nose", "tail"]])
        self.assertEqual(len(cfg["video_sets"]), 2)
        with (directory / "frame-map.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        for video in cfg["video_sets"]:
            with self.subTest(video=video):
                group = [r for r in rows if Path(video).name == Path(r["video"]).name]
                prefix = directory / "labeled-data" / Path(video).stem / "CollectedData_Robot"
                data = pd.read_hdf(str(prefix) + ".h5", key="df_with_missing")
                parsed = pd.read_csv(str(prefix) + ".csv", header=[0, 1, 2], index_col=[0, 1, 2])
                pd.testing.assert_frame_equal(data, parsed, check_dtype=False)
                self.assertEqual(data.columns.names, ["scorer", "bodyparts", "coords"])
                self.assertEqual(len(data), len(group))
                decoded = subprocess.check_output([
                    get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", video,
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                ])
                for i, row in enumerate(group):
                    p = Path(row["labeled_frame"])
                    xy = data.loc[p.parts].to_numpy()
                    np.testing.assert_allclose(xy[:2], [12.5 + int(Path(row["image"]).stem), 21.25])
                    self.assertTrue(np.isnan(xy[2:]).all())
                    with Image.open(directory / p) as output, Image.open(self.inputs / row["image"]) as source:
                        self.assertEqual(source.tobytes(), output.tobytes())
                        size = len(source.tobytes())
                        self.assertEqual(decoded[i * size : (i + 1) * size], source.tobytes())
                    self.assertEqual(str(i), row["frame_idx"])
                self.assertEqual(len(decoded), len(group) * size)
        with self.assertRaises(FileExistsError):
            export_deeplabcut(self.records, self.inputs, directory)

    @unittest.skipUnless(installed("deeplabcut"), "Install DeepLabCut to test PyTorch training-dataset creation")
    def test_real_deeplabcut_training_dataset(self):
        import deeplabcut
        import pandas as pd

        directory = self.root / "project"
        config = export_deeplabcut(self.records, self.inputs, directory)
        deeplabcut.check_labels(str(config))
        self.assertEqual(len(list((directory / "labeled-data").glob("*_labeled/*.png"))), len(self.records))
        deeplabcut.create_training_dataset(str(config), userfeedback=False)
        merged = list((directory / "training-datasets").rglob("CollectedData_keypoint_draft.h5"))
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(pd.read_hdf(merged[0])), len(self.records))
        self.assertTrue(list((directory / "training-datasets").rglob("*.pickle")))
        self.assertTrue(list((directory / "dlc-models-pytorch").rglob("pytorch_config.yaml")))

    @unittest.skipUnless(installed("sleap_io"), "Install sleap-io for SLP round-trip")
    def test_portable_sleap_user_instances(self):
        import numpy as np
        import sleap_io as sio

        source = self.inputs / self.records[3]["image"]
        with Image.open(source) as handle:
            rgba = handle.convert("RGBA")
        rgba.save(source)
        path = self.root / "original.slp"
        export_sleap(self.records, self.inputs, path, edges=[("nose", "tail")])
        with self.assertRaises(FileExistsError):
            export_sleap(self.records, self.inputs, path)
        shutil.rmtree(self.inputs)
        path = path.rename(self.root / "relocated.slp")
        labels = sio.load_slp(str(path))
        self.assertEqual(len(labels), 5)
        self.assertEqual(labels.skeleton.node_names, ["nose", "tail", "paw"])
        self.assertEqual(labels.skeleton.edge_names, [("nose", "tail")])
        for i, frame in enumerate(labels):
            original, = frame.video.source_video.filename
            self.assertEqual(Path(original).resolve(), (self.inputs / self.records[i]["image"]).resolve())
            self.assertEqual(len(frame.user_instances), 1)
            inst = frame.user_instances[0]
            self.assertEqual(inst.track.name, "target")
            self.assertEqual(inst.numpy()[0].tolist(), [12.5 + i, 21.25])
            self.assertTrue(np.isnan(inst.numpy()[1:]).all())
            pixels = frame.video[frame.frame_idx]
            self.assertEqual(tuple(pixels[0, 0]), (203, 11 + i, 72))
            self.assertEqual(tuple(pixels[21, 12]), (1, 2, 251))
        if installed("sleap"):
            from sleap.sleap_io_adaptors.lf_labels_utils import labels_load_file

            editable = labels_load_file(str(path))
            instance, = editable[0].user_instances
            instance.points["xy"][0] = (4.25, 5.5)
            edited_path = self.root / "edited.slp"
            sio.save_slp(editable, str(edited_path), embed=True, verbose=False)
            reloaded = labels_load_file(str(edited_path))
            np.testing.assert_equal(reloaded[0].user_instances[0].numpy()[0], (4.25, 5.5))
            np.testing.assert_equal(reloaded[0].video[0][0, 0], (203, 11, 72))

    @unittest.skipUnless(installed("sleap_nn"), "Install sleap-nn to verify training samples")
    def test_real_sleap_training_sample(self):
        import numpy as np
        import sleap_io as sio
        from omegaconf import DictConfig
        from sleap_nn.data.custom_datasets import SingleInstanceDataset

        path = export_sleap(self.records, self.inputs, self.root / "training.slp")
        shutil.rmtree(self.inputs)
        labels = sio.load_slp(str(path))
        dataset = SingleInstanceDataset(
            [labels], DictConfig({"sigma": 1.5, "output_stride": 1}), max_stride=1, ensure_rgb=True,
        )
        self.assertEqual(len(dataset), len(self.records))
        sample = dataset[0]
        self.assertEqual(sample["num_instances"], 1)
        np.testing.assert_allclose(sample["instances"].numpy()[0, 0, 0], [12.5, 21.25])
        maps = sample["confidence_maps"]
        self.assertGreater(maps[0, 0].max().item(), 0.8)
        self.assertEqual(maps[0, 1:].max().item(), 0.0)

    @unittest.skipUnless(installed("pandas", "tables", "imageio_ffmpeg", "yaml"), "Install DLC export dependencies")
    def test_single_animal_project_rejects_ambiguous_input(self):
        self.records[0]["instances"].append({**self.records[0]["instances"][0], "id": "second"})
        with self.assertRaisesRegex(ValueError, "one target"):
            export_deeplabcut(self.records, self.inputs, self.root / "out")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
