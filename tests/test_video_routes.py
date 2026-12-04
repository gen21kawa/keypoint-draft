"""The video picker, sampler and editor share one persistent, local project."""

import subprocess
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe

from keypoint_draft.annotate import image_files
from keypoint_draft.server import create_app


class VideoRouteTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.video = self.root / "Animal (試験) 8.mkv"
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=48x32:rate=4:duration=2", "-c:v", "ffv1", str(self.video)], check=True)
        self.client = create_app(demo_dir=self.root / "demo").test_client()

    def post(self, route, **data):
        response = self.client.post("/api/" + route, json=data)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def test_select_preview_annotate_extend_and_reopen(self):
        with patch("keypoint_draft.server.Annotator.annotate") as infer:
            info = self.post("video/inspect", path=str(self.video))
            self.assertEqual((info["total_frames"], info["selected"]), (8, []))
            source = {"path": str(self.video), "source_id": info["source_id"]}
            preview = self.client.get("/api/video/preview", query_string={**source, "frame": 3})
            self.assertEqual(preview.status_code, 200)
            self.assertEqual(Image.open(BytesIO(preview.data)).size, (48, 32))
            project = self.post("video/open", **source, method="uniform", count=3, previous_project_id=None)["project"]
            self.assertEqual(project["video_source"]["path"], str(self.video))
            self.assertEqual(self.post("video/inspect", path=str(self.video))["selected"], [0, 4, 7])
            first = project["frames"][0]["id"]
            frame_url = f"/api/frame/{first}"
            frame = self.client.get(frame_url, query_string={"project_id": project["id"]}).get_json()
            saved = self.post(f"frame/{first}", project_id=project["id"], revision=frame["revision"],
                              points={"nose": {"x": 7, "y": 13, "visibility": "visible"}}, reviewed=True)
            self.assertTrue(saved["reviewed"])
            for method, args in [("exact", {"indices": [1, 4]}), ("diverse", {"count": 4}), ("resume", {})]:
                project = self.post("video/open", **source, method=method, previous_project_id=project["id"], **args)["project"]
                self.assertEqual(project["counts"], {"all": 1, "reviewed": 1})
                current = self.client.get(frame_url, query_string={"project_id": project["id"]}).get_json()
                self.assertEqual(current["points"]["nose"]["x"], 7)
            # Opening an ordinary image folder must never bring its generated video projects into an API run.
            plain = self.root / "reference.png"
            Image.new("RGB", (10, 10)).save(plain)
            self.assertEqual(image_files(self.root, None)[1], [plain])
            infer.assert_not_called()

    def test_unusable_requests_leave_current_project_untouched(self):
        info = self.post("video/inspect", path=str(self.video))
        source = {"path": str(self.video), "source_id": info["source_id"]}
        for data in ({"method": "exact", "indices": [8]}, {"method": "uniform", "count": False},
                     {"method": "diverse", "count": 9}, {"method": "resume"}, {"method": "everything"}):
            self.assertEqual(self.client.post("/api/video/open", json={**source, **data}).status_code, 400)
        for extra in ({"source_id": "stale"}, {"previous_project_id": "other-project"}):
            response = self.client.post("/api/video/open", json={**source, "method": "exact", "indices": [0], **extra})
            self.assertEqual(response.status_code, 409)
        self.assertIsNone(self.client.get("/api/state").get_json()["project"])
        self.assertEqual(self.post("video/inspect", path=str(self.video))["selected"], [])

    def test_video_file_browser_and_native_picker(self):
        files = self.client.get("/api/folders", query_string={"path": str(self.root), "kind": "video"}).get_json()
        self.assertEqual(files["videos"], [{"name": self.video.name, "path": str(self.video)}])
        with patch("keypoint_draft.server.choose_native_video", side_effect=[None, str(self.video)]):
            self.assertEqual(self.post("videos/choose")["status"], "cancelled")
            self.assertEqual(self.post("videos/choose")["path"], str(self.video))


if __name__ == "__main__":
    unittest.main()
