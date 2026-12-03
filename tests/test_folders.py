"""Exercise the browser's local directory chooser without opening a project."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from keypoint_draft.server import create_app


class FolderChooserTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.client = create_app(demo_dir=self.root / "demo").test_client()

    def browse(self, path):
        return self.client.get("/api/folders", query_string={"path": str(path)})

    def test_browse_home_and_nested_folders(self):
        for name in ("zebra", "Images & scans", ".hidden"):
            (self.root / name).mkdir()
        (self.root / "sample.jpg").touch()
        with patch("keypoint_draft.folders.Path.home", return_value=self.root):
            response = self.client.get("/api/folders")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["path"], str(self.root))
        self.assertEqual(data["home"], str(self.root))
        self.assertIn({"name": "Home", "path": str(self.root)}, data["locations"])
        self.assertEqual(data["folders"], [
            {"name": name, "path": str(self.root / name)} for name in ("Images & scans", "zebra")
        ])
        child = self.browse(data["folders"][0]["path"]).get_json()
        self.assertEqual(child["folders"], [])
        self.assertEqual(child["parent"], str(self.root))
        self.assertEqual(self.client.get("/api/state").get_json()["project"], None)

    def test_listing_errors_and_origin_protection(self):
        source = self.root / "one.png"
        source.touch()
        for path in (source, self.root / "absent", "invalid\x00path"):
            with self.subTest(path=path):
                response = self.browse(path)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.get_json()["error"])
        with patch("keypoint_draft.folders.os.scandir", side_effect=PermissionError):
            self.assertIn("permission", self.browse(self.root).get_json()["error"])
        response = self.client.get("/api/folders", headers={"Origin": "https://unrelated.example"})
        self.assertEqual(response.status_code, 403)
