"""Local representative-frame selection on real lossless, variable-rate clips."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from keypoint_draft.video import _sync_args, sample_indices
from keypoint_draft.video_selection import diverse_indices


class VideoSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "odd size & variable rate.mkv"

    def make_video(self, colors):
        frames = np.empty((len(colors), 9, 13, 3), dtype=np.uint8)
        frames[:] = np.array(colors, dtype=np.uint8)[:, None, None, :]
        # Beginning at frame four, gaps in presentation time are five times larger.
        subprocess.run([get_ffmpeg_exe(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "13x9", "-r", "10", "-i", "pipe:0", "-vf", r"setpts=if(lt(N\,3)\,N\,5*N-12)",
                        *_sync_args(), "-c:v", "ffv1", "-threads:v", "1", str(self.path)],
                       input=frames.tobytes(), capture_output=True, check=True)

    def test_rare_visual_groups_represented_by_original_frame_indices(self):
        colors = [(150, 10, 10)] * 224 + [(10, 150, 10)] * 11 + [(10, 10, 150)] * 6
        self.make_video(colors)
        result = diverse_indices(self.path, len(colors), 3)
        self.assertEqual(result, sorted(set(result)))
        self.assertEqual(len(result), 3)
        self.assertEqual({colors[index] for index in result}, set(colors))
        self.assertEqual(diverse_indices(self.path, len(colors), 3), result)
        self.assertEqual(colors[diverse_indices(self.path, len(colors), 1)[0]], colors[0])

    def test_static_frames_and_nearly_full_or_invalid_requests(self):
        self.make_video([(31, 83, 12)] * 6)
        for count in (1, 4, 5, 6):
            with self.subTest(count=count):
                self.assertEqual(diverse_indices(self.path, 6, count), sample_indices(6, count))
        for count in (0, -1, 7):
            with self.subTest(count=count), self.assertRaises(ValueError):
                diverse_indices(self.path, 6, count)
        with self.assertRaisesRegex(ValueError, "read the video"):
            diverse_indices(self.path, 60, 5)

    def test_large_requests_use_a_bounded_candidate_set_and_return_every_requested_index(self):
        def thumbnails(_path, _total, count):
            self.assertLessEqual(count, 512)
            return (np.arange(count) % 7).astype(np.uint8)[:, None]

        with patch("keypoint_draft.video_selection._thumbnails", side_effect=thumbnails):
            selected = diverse_indices(self.path, 2_000_000, 1_500)
        self.assertEqual(len(selected), 1_500)
        self.assertEqual(selected, sorted(set(selected)))
        self.assertGreaterEqual(selected[0], 0)
        self.assertLess(selected[-1], 2_000_000)
