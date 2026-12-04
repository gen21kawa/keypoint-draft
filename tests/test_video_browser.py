"""Optional end-to-end tests for choosing frames from a local video."""

import os
import subprocess
import unittest
from pathlib import Path

import test_browser


@unittest.skipUnless(os.environ.get("KEYPOINT_DRAFT_BROWSER_TEST") == "1", "Optional browser release check")
class VideoBrowserTests(unittest.TestCase):
    def setUp(self):
        from imageio_ffmpeg import get_ffmpeg_exe

        self.app = test_browser.BrowserTests()
        self.addCleanup(self.app.doCleanups)
        self.app.setUp()
        self.page = self.app.page
        self.video = Path(self.app.temp.name).resolve() / "mouse & tail.mkv"
        subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=96x64:rate=4:duration=3", "-c:v", "ffv1", str(self.video)], check=True)
        self.runs = []
        self.page.route("**/api/run", lambda route: (self.runs.append(route.request), route.abort()))
        self.page.route("**/api/run-all", lambda route: (self.runs.append(route.request), route.abort()))

    def open_method(self, button):
        with self.page.expect_response("**/api/video/open") as response:
            self.page.get_by_role("button", name=button, exact=True).click()
        self.assertTrue(response.value.ok, response.value.text())
        return response.value.request.post_data_json

    def test_preview_exact_numbers_and_resume_saved_annotation(self):
        from playwright.sync_api import expect

        page = self.page
        page.route("**/api/videos/choose", lambda route: route.fulfill(json={"status": "unavailable"}))
        page.get_by_role("button", name="Open video…").click()
        video_dialog = page.locator("#video-dialog")
        video_dialog.get_by_role("button", name="Browse…").click()
        chooser = page.locator("#folder-picker")
        expect(chooser).to_be_visible()
        chooser.get_by_label("Current folder").fill(str(self.video.parent))
        chooser.get_by_role("button", name="Go", exact=True).click()
        chooser.get_by_role("button", name=self.video.name, exact=True).click()
        expect(page.locator("#video-total")).to_contain_text("numbered 0 to 11")
        page.locator("#video-method").select_option("exact")
        expect(page.locator("#video-preview")).to_have_attribute("alt", "Video frame 0")
        expect(page.locator("#video-preview")).to_be_visible()
        page.get_by_role("button", name="Add frame", exact=True).click()
        page.locator("#preview-index").fill("4")
        expect(page.locator("#video-preview")).to_have_attribute("alt", "Video frame 4")
        expect(page.locator("#video-preview")).to_be_visible()
        page.get_by_role("button", name="Add frame", exact=True).click()
        expect(page.locator("#video-indices")).to_have_value("0, 4")
        page.locator("#video-indices").fill("0, 12")
        page.get_by_role("button", name="Extract frames", exact=True).click()
        self.assertFalse(page.locator("#video-indices").evaluate("el => el.validity.valid"))
        page.locator("#video-indices").fill("0, 4")
        req = self.open_method("Extract frames")
        self.assertEqual((req["method"], req["indices"]), ("exact", [0, 4]))
        expect(video_dialog).to_be_hidden()
        expect(page.locator("#settings")).to_be_visible()
        self.assertEqual(len(self.app.project()["frames"]), 2)
        page.locator("#target").fill("sample mouse")
        page.get_by_role("button", name="Start annotation").click()
        expect(page.get_by_role("button", name="Run model")).to_be_enabled()
        expect(page.locator("#review-summary")).to_contain_text(self.video.name)
        expect(page.locator("#frames option")).to_have_text(["Frame 0", "Frame 4"])
        expect(page.locator("#frame-count")).to_have_text("1 / 2")
        with page.expect_response("**/api/run-all/preview") as preview:
            page.locator("#run-all").click()
        counts = preview.value.json()
        self.assertEqual((counts["total"], counts["pending"]), (2, 2))
        dialog = page.locator("#batch-dialog")
        expect(dialog).to_contain_text(self.app.project()["config"]["model"])
        page.locator("#cancel-batch").click()
        expect(dialog).to_be_hidden()
        page.get_by_role("button", name="Next frame").click()
        expect(page.locator("#stage")).to_have_attribute("aria-label", "Editable landmarks on Frame 4")
        expect(page.locator("#frame-count")).to_have_text("2 / 2")
        page.get_by_role("button", name="Previous frame").click()
        expect(page.locator("#stage")).to_have_attribute("aria-label", "Editable landmarks on Frame 0")
        expect(page.get_by_role("button", name="Run model")).to_be_enabled()
        self.app.wait_for_save(lambda: page.mouse.click(*self.app.screen_point(15, 15)))
        page.get_by_role("button", name="Setup", exact=True).click()
        page.get_by_role("button", name="Open video…").click()
        expect(page.locator("#video-existing")).to_contain_text("2 saved frames")
        req = self.open_method("Reopen saved frames")
        self.assertEqual(req["method"], "resume")
        expect(page.locator("#review")).to_be_visible()
        reopened = self.app.frame()
        self.assertAlmostEqual(reopened["points"]["nose"]["x"], 15, delta=1)
        self.assertEqual(self.app.project()["config"]["target"], "sample mouse")
        self.assertEqual(self.runs, [])
        self.assertEqual(self.app.errors, [])

    def test_native_selection_and_both_sampling_methods(self):
        from playwright.sync_api import expect

        page = self.page
        page.route("**/api/videos/choose", lambda route: route.fulfill(json={"status": "selected", "path": str(self.video)}))
        page.get_by_role("button", name="Open video…").click()
        page.locator("#video-dialog").get_by_role("button", name="Browse…").click()
        expect(page.locator("#video-count")).to_be_visible()
        page.locator("#video-count").fill("2")
        req = self.open_method("Extract frames")
        self.assertEqual((req["method"], req["count"]), ("uniform", 2))
        expect(page.locator("#settings")).to_be_visible()
        first = {f["name"] for f in self.app.project()["frames"]}
        self.assertEqual(len(first), 2)
        page.locator("#target").fill("awake mouse")
        page.get_by_role("button", name="Open video…").click()
        expect(page.locator("#video-existing")).to_contain_text("2 saved frames")
        page.locator("#video-method").select_option("diverse")
        page.locator("#video-count").fill("5")
        req = self.open_method("Add frames")
        self.assertEqual((req["method"], req["count"]), ("diverse", 5))
        expect(page.locator("#video-dialog")).to_be_hidden()
        final = {f["name"] for f in self.app.project()["frames"]}
        self.assertTrue(first.issubset(final))
        self.assertGreaterEqual(len(final), 5)
        page.get_by_role("button", name="Open video…").click()
        page.locator("#video-method").select_option("all")
        expect(page.locator("#video-count")).to_be_hidden()
        req = self.open_method("Add frames")
        self.assertEqual(req["method"], "all")
        self.assertEqual([f["source_frame_idx"] for f in self.app.project()["frames"]], list(range(12)))
        self.assertEqual(self.app.project()["config"]["target"], "awake mouse")
        self.assertEqual(self.runs, [])
        self.assertEqual(self.app.errors, [])
