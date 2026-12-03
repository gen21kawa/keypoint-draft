"""Exercise the system picker contract without displaying a desktop dialog."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from keypoint_draft.native_folder import NativePickerUnavailable
from keypoint_draft.server import create_app


class NativeRouteTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.app = create_app(demo_dir=self.root / "demo")
        self.client = self.app.test_client()
        self.route = "/api/folders/choose"

    def test_selection_cancel_and_fallback(self):
        with patch("keypoint_draft.server.choose_native_folder") as picker:
            picker.side_effect = [str(self.root), None, NativePickerUnavailable()]
            reply = self.client.post(self.route, json={"initial": str(self.root)})
            self.assertEqual(reply.get_json(), {"status": "selected", "path": str(self.root)})
            picker.assert_called_once_with(str(self.root))
            self.assertEqual(self.client.post(self.route, json={}).get_json(), {"status": "cancelled"})
            self.assertEqual(self.client.post(self.route, json={}).get_json(), {"status": "unavailable"})
            self.assertIsNone(self.client.get("/api/state").get_json()["project"])

    def test_only_local_json_requests_can_launch_the_picker(self):
        with patch("keypoint_draft.server.choose_native_folder") as picker:
            self.assertEqual(self.client.get(self.route).status_code, 405)
            self.assertEqual(self.client.post(self.route, data="pick").status_code, 415)
            self.assertEqual(self.client.post(self.route, json={}, headers={"Origin": "https://elsewhere.example"}).status_code, 403)
            self.assertEqual(self.client.post(self.route, json={"initial": ["tmp"]}).status_code, 400)
            picker.assert_not_called()

    def test_second_tab_can_browse_while_the_system_dialog_is_open(self):
        shown, dismiss = Event(), Event()

        def dialog(initial):
            shown.set()
            self.assertTrue(dismiss.wait(timeout=5))
            return str(self.root)

        with patch("keypoint_draft.server.choose_native_folder", side_effect=dialog) as picker, ThreadPoolExecutor() as pool:
            pending = pool.submit(self.app.test_client().post, self.route, json={})
            try:
                self.assertTrue(shown.wait(timeout=5))
                self.assertEqual(self.client.post(self.route, json={}).get_json(), {"status": "unavailable"})
                self.assertEqual(self.client.get("/api/folders", query_string={"path": str(self.root)}).status_code, 200)
                active_id = self.client.post("/api/demo", json={}).get_json()["project"]["id"]
            finally:
                dismiss.set()
            selection = pending.result(timeout=5).get_json()
            picker.assert_called_once()
        reply = self.client.post("/api/open", json={"image_dir": selection["path"], "previous_project_id": None})
        self.assertEqual(reply.status_code, 409)
        self.assertEqual(self.client.get("/api/state").get_json()["project"]["id"], active_id)
