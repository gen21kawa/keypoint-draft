"""Read back actual FFmpeg frames to verify selection and saved video provenance."""

import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image

from keypoint_draft import video


def write_video(path, *, count=11, vfr=False, width=35, height=15):
    pixels = b"".join(bytes((i % 256, 92, 180)) * width * height for i in range(count))
    args = [get_ffmpeg_exe(), "-y", "-nostdin", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", "10", "-i", "pipe:0"]
    if vfr:
        args += ["-vf", "setpts='if(lt(N,3),N,3+(N-3)*5)'"]
    subprocess.run([*args, *video._sync_args(), "-c:v", "png", str(path)], input=pixels, check=True)


class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "Møuse 実験 50% #1.MOV"

    def test_uniform_sampling_and_exact_index_validation(self):
        self.assertEqual(video.sample_indices(3, 3), [0, 1, 2])
        self.assertEqual(video.sample_indices(11, 1), [5])
        self.assertEqual(video.sample_indices(10, 1), [4])
        self.assertEqual(video.sample_indices(11, 4), [0, 3, 7, 10])
        self.assertEqual(video.validate_indices(11, [7, 1, 1, 0]), [0, 1, 7])
        for total, count in [(10, False), (10, 3.5), (10, 0), (10, 11), (0, 1)]:
            with self.subTest(total=total, count=count), self.assertRaises(ValueError):
                video.sample_indices(total, count)
        for indices in (None, [], [-1], [3], [True], ["0"]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                video.validate_indices(3, indices)

    def test_vfr_count_exact_pngs_preview_and_offline_origin(self):
        self.source = self.source.with_suffix(".mkv")
        write_video(self.source, vfr=True)
        info = video.inspect_video(self.source)
        self.assertEqual(info["total_frames"], 11)
        self.assertEqual(info["selected"], [])
        with patch.object(video, "_frame_count", side_effect=AssertionError("Repeated full count")):
            with Image.open(BytesIO(video.preview_frame(self.source, info["source_id"], 7))) as preview:
                self.assertEqual(preview.size, (35, 15))
                self.assertEqual(preview.getpixel((0, 0)), (7, 92, 180))
            root = video.extract_video(self.source, info["source_id"], [10, 7, 0, 3])
            self.assertEqual(video.inspect_video(self.source)["selected"], [0, 3, 7, 10])
            with self.assertRaisesRegex(ValueError, "indices"):
                video.preview_frame(self.source, info["source_id"], 11)
        # Export mapping survives moving or deleting the original file.
        self.source.unlink()
        origin = video.video_origin(root)
        self.assertEqual(origin["path"], str(self.source.resolve()))
        self.assertEqual(origin["source_id"], info["source_id"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            video.verify_video_source(origin)
        for name, i in origin["frames"].items():
            self.assertIn(self.source.stem, name)
            with Image.open(root / name) as image:
                self.assertEqual(image.size, (35, 15))
                self.assertEqual(image.getpixel((0, 0)), (i, 92, 180))
        self.assertIsNone(video.video_origin(self.folder))

    def test_additive_selection_and_source_replacement(self):
        write_video(self.source)
        source_id = video.inspect_video(self.source)["source_id"]
        root = video.extract_video(self.source, source_id, [1, 3])
        first = next(k for k, v in video.video_origin(root)["frames"].items() if v == 1)
        timestamp = (root / first).stat().st_mtime_ns
        with patch.object(video.hashlib, "file_digest", side_effect=AssertionError("Rehashed identical movie")):
            self.assertEqual(video.verify_video_source(video.video_origin(root)), self.source.resolve())
        with patch.object(video, "_stage", side_effect=AssertionError("Repeat extraction")):
            self.assertEqual(video.extract_video(self.source, source_id, [1, 3]), root)
        # Independent editor requests cannot lose a committed selection.
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(video.extract_video, self.source, source_id, group) for group in ([1, 4], [2, 5])]
            self.assertTrue(all(f.result() == root for f in futures))
        self.assertEqual(video.inspect_video(self.source)["selected"], [1, 2, 3, 4, 5])
        self.assertEqual((root / first).stat().st_mtime_ns, timestamp)
        write_video(self.source, count=2)
        with self.assertRaisesRegex(ValueError, "changed"):
            video.verify_video_source(video.video_origin(root))
        next_source = video.inspect_video(self.source)
        self.assertNotEqual(next_source["source_id"], source_id)
        self.assertEqual(next_source["selected"], [])
        with self.assertRaisesRegex(ValueError, "changed"):
            video.extract_video(self.source, source_id, [0])
        self.assertNotEqual(video.extract_video(self.source, next_source["source_id"], [0]), root)
        self.assertEqual(video.video_origin(root)["selected"], [1, 2, 3, 4, 5])

    def test_resume_after_moving_video_and_workspace_refreshes_origin(self):
        from keypoint_draft.project import Project

        write_video(self.source)
        ident = video.inspect_video(self.source)["source_id"]
        root = video.extract_video(self.source, ident, [2, 4])
        project = Project(root)
        row = project.state()["frames"][0]
        first = project.frame(row["id"])
        edit = {"nose": {"x": 4, "y": 7, "visibility": "visible"}}
        saved = project.edit(row["id"], {"revision": first["revision"], "points": edit, "reviewed": True})
        timestamp = (root / first["name"]).stat().st_mtime_ns

        directory = self.folder / "relocated"
        directory.mkdir()
        movie = self.source.rename(directory / self.source.name)
        workspace = root.parent.parent
        workspace.rename(directory / workspace.name)
        with patch.object(video, "_stage", side_effect=AssertionError("Re-extracted moved PNGs")):
            moved = video.extract_video(movie, ident, [2, 4])
        origin = video.video_origin(moved)
        self.assertEqual(origin["path"], str(movie.resolve()))
        self.assertEqual(video.verify_video_source(origin), movie.resolve())
        self.assertEqual(origin["selected"], [2, 4])
        self.assertEqual((moved / first["name"]).stat().st_mtime_ns, timestamp)
        restored = Project(moved).frame(row["id"])
        self.assertEqual(restored["points"], saved["points"])
        self.assertTrue(restored["reviewed"])

    def test_failed_selection_never_commits_partial_frames(self):
        write_video(self.source)
        ident = video.inspect_video(self.source)["source_id"]
        root = video.extract_video(self.source, ident, [0])
        original = video.video_origin(root)

        def partial(path, missing, stage):
            (stage / video._name(path, missing[0])).write_bytes(b"incomplete")
            raise ValueError("Decode failure")

        with patch.object(video, "_stage", side_effect=partial), self.assertRaisesRegex(ValueError, "Decode failure"):
            video.extract_video(self.source, ident, [0, 1, 2])
        self.assertEqual(video.video_origin(root), original)
        self.assertEqual({p.name for p in root.iterdir()}, set(original["frames"]))
        self.assertEqual(video.extract_video(self.source, ident, [1]), root)

    def test_large_irregular_selection_decodes_in_one_pass(self):
        write_video(self.source, count=360, width=4, height=2)
        ident = video.inspect_video(self.source)["source_id"]
        chosen = [i for i in range(360) if i % 5 in (1, 3, 4)]
        with patch.object(video, "_decode", wraps=video._decode) as decode:
            root = video.extract_video(self.source, ident, chosen)
            self.assertEqual(decode.call_count, 1)
        for name, i in video.video_origin(root)["frames"].items():
            with Image.open(root / name) as image:
                self.assertEqual(image.getpixel((0, 0)), (i % 256, 92, 180))

    def test_display_rotation_matches_full_frame_and_thumbnail(self):
        import re
        from imageio_ffmpeg import get_ffmpeg_version

        src = self.folder / "unrotated.mov"
        write_video(src, count=2, width=800, height=400)
        # Older FFmpeg builds set the rotation matrix from stream metadata.
        version = re.search(r"\d+", get_ffmpeg_version())
        if version and int(version.group()) >= 6:
            options = ["-display_rotation:v:0", "90", "-i", str(src), "-c", "copy"]
        else:
            options = ["-i", str(src), "-c", "copy", "-metadata:s:v:0", "rotate=90"]
        subprocess.run([get_ffmpeg_exe(), "-v", "error", *options, str(self.source)], check=True)
        ident = video.inspect_video(self.source)["source_id"]
        root = video.extract_video(self.source, ident, [1])
        with Image.open(next(root.glob("*.png"))) as image:
            self.assertEqual(image.size, (400, 800))
        with Image.open(BytesIO(video.preview_frame(self.source, ident, 1))) as preview:
            self.assertEqual(preview.size, (320, 640))


if __name__ == "__main__":
    unittest.main()
