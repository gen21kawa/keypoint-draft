"""Native exports keep sparse source movie indices and the exact displayed pixels."""

import csv
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import sleap_io as sio
import yaml
from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe

from keypoint_draft.export import export_deeplabcut, export_sleap
from keypoint_draft.video import extract_video, inspect_video, video_origin
from test_exports import installed


class VideoExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.movie = self.root / "cam A.session.mkv"
        ramp = np.arange(63 * 47 * 3, dtype=np.uint8).reshape(47, 63, 3)
        self.pixels = np.array([ramp ^ i for i in range(17)])
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "63x47", "-r", "10", "-i", "pipe:0", "-c:v", "ffv1", str(self.movie)],
                       input=self.pixels.tobytes(), check=True)
        self.indices = [2, 4, 11, 14]
        self.source_id = inspect_video(self.movie)["source_id"]
        self.frames = extract_video(self.movie, self.source_id, [0, *self.indices, 16])
        self.records = [{"image": name, "width": 63, "height": 47, "instances": [
            {"id": "mouse", "keypoints": {"ear": {"x": i + 0.25, "y": 5.5, "visibility": "visible", "valid": True}}}]}
            for name, i in video_origin(self.frames)["frames"].items() if i in self.indices]

    def test_sleap_portable_sparse_video_without_the_movie_or_extracted_images(self):
        self.movie.unlink()
        slp = export_sleap(self.records, self.frames, self.root / "video.slp")
        shutil.rmtree(self.frames)
        moved = slp.rename(self.root / "relocated.slp")
        labels = sio.load_slp(moved)
        self.assertEqual(labels.provenance["source_video_sha256"], self.source_id)
        video, = labels.videos
        self.assertEqual(Path(video.source_video.filename), self.movie)
        self.assertEqual(tuple(video.source_video.shape), self.pixels.shape)
        self.assertEqual(sorted(video.backend.embedded_frame_inds), self.indices)
        self.assertEqual([frame.frame_idx for frame in labels], self.indices)
        for frame in labels:
            i = frame.frame_idx
            np.testing.assert_equal(video[i], self.pixels[i])
            np.testing.assert_allclose(frame.user_instances[0].numpy(), [[i + 0.25, 5.5]])
        if installed("sleap", "sleap_nn"):
            from omegaconf import DictConfig
            from sleap.sleap_io_adaptors.lf_labels_utils import labels_load_file
            from sleap_nn.data.custom_datasets import SingleInstanceDataset

            editable = labels_load_file(str(moved))
            ds = SingleInstanceDataset([editable], DictConfig({"sigma": 1.5, "output_stride": 1}),
                                       max_stride=1, ensure_rgb=True)
            self.assertEqual(len(ds), len(self.indices))
            np.testing.assert_allclose(ds[1]["instances"].numpy()[0, 0, 0], [4.25, 5.5])

    def test_deeplabcut_source_paths_frame_numbers_and_native_training(self):
        directory = self.root / "dlc"
        config = export_deeplabcut(self.records, self.frames, directory)
        cfg = yaml.safe_load(config.read_text(encoding="utf8"))
        self.assertEqual(list(cfg["video_sets"]), [str(self.movie)])
        self.assertFalse(any((directory / "videos").iterdir()))
        folder = directory / "labeled-data" / self.movie.stem
        data = pd.read_hdf(folder / "CollectedData_keypoint_draft.h5")
        csv_data = pd.read_csv(folder / "CollectedData_keypoint_draft.csv", header=[0, 1, 2], index_col=[0, 1, 2])
        pd.testing.assert_frame_equal(data, csv_data)
        with (directory / "frame-map.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["frame_idx"]) for row in rows], self.indices)
        for row, i in zip(rows, self.indices):
            self.assertEqual(Path(row["video"]), self.movie)
            rel = Path("labeled-data") / self.movie.stem / f"img{i:02d}.png"
            self.assertEqual(Path(row["labeled_frame"]), rel)
            with Image.open(directory / rel) as image:
                np.testing.assert_equal(image, self.pixels[i])
            np.testing.assert_equal(data.loc[rel.parts].to_numpy(), [i + 0.25, 5.5])
        if installed("deeplabcut"):
            import deeplabcut

            deeplabcut.check_labels(str(config))
            deeplabcut.create_training_dataset(str(config), userfeedback=False)
            merged, = (directory / "training-datasets").rglob("CollectedData_keypoint_draft.h5")
            self.assertEqual(pd.read_hdf(merged).index.to_list(), data.index.to_list())

    def test_missing_and_replaced_source_declines_dlc_export(self):
        original = self.movie.read_bytes()
        self.movie.unlink()
        dest = self.root / "dlc"
        with self.assertRaises(ValueError):
            export_deeplabcut(self.records, self.frames, dest)
        self.assertFalse(dest.exists())
        self.movie.write_bytes(original + b"changed movie")
        self.assertNotEqual(hashlib.sha256(self.movie.read_bytes()).hexdigest(), self.source_id)
        with self.assertRaises(ValueError):
            export_deeplabcut(self.records, self.frames, dest)
        self.assertFalse(dest.exists())
