"""Optional Chrome release checks for setting up a project without model requests."""

import os
import unittest
from pathlib import Path

import test_browser


@unittest.skipUnless(os.environ.get("KEYPOINT_DRAFT_BROWSER_TEST") == "1", "Optional browser release check")
class SetupBrowserTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        from playwright.sync_api import expect

        # Compose the shared CLI/Chromium fixture without collecting its tests again.
        self.app = test_browser.BrowserTests()
        self.addCleanup(self.app.doCleanups)
        self.app.setUp()
        self.page = self.app.page
        self.model_requests = []

        def block_model(route):
            self.model_requests.append(route.request.post_data)
            route.abort()

        self.page.route("**/api/run", block_model)
        images = Path(self.app.temp.name) / "images"
        images.mkdir()
        Image.new("RGB", (96, 64)).save(images / "mouse.png")
        self.page.locator("#image-dir").fill(str(images))
        self.page.get_by_role("button", name="Open folder", exact=True).click()
        expect(self.page.locator("#settings")).to_be_visible()

    def import_file(self, path, *, valid=True):
        with self.page.expect_file_chooser() as chooser:
            self.page.locator("#import-skeleton").click()
        with self.page.expect_response(lambda r: "/api/skeleton?" in r.url) as response:
            chooser.value.set_files(path)
        self.assertEqual(response.value.ok, valid, f"{path.name} returned HTTP {response.value.status}")

    def start_annotation(self):
        from playwright.sync_api import expect

        self.page.get_by_role("button", name="Start annotation").click()
        expect(self.page.get_by_role("heading", name="Annotate keypoints")).to_be_visible()
        expect(self.page.get_by_role("button", name="Run model")).to_be_enabled()

    def test_import_sleap_and_deeplabcut_and_edit_landmarks(self):
        import sleap_io as sio
        from playwright.sync_api import expect

        initial = self.app.project()["config"]
        folder = Path(self.app.temp.name)
        exported = folder / "mouse.json"
        sio.save_skeleton(sio.Skeleton(nodes=["snout", "rump"], edges=[("snout", "rump")]), exported)
        self.import_file(exported)
        keypoints = self.page.locator("#keypoints")
        expect(keypoints).to_have_value("snout\nrump")
        self.assertEqual(self.app.project()["config"], initial)
        self.start_annotation()
        config = self.app.project()["config"]
        self.assertEqual([p["name"] for p in config["keypoints"]], ["snout", "rump"])
        self.assertEqual(config["edges"], [["snout", "rump"]])

        self.page.get_by_role("button", name="Setup", exact=True).click()
        dlc = folder / "config.yaml"
        dlc.write_text("bodyparts: [ear, nose]\nskeleton: [[ear, nose]]\n", encoding="utf-8")
        self.import_file(dlc)
        expect(keypoints).to_have_value("ear\nnose")
        draft = "ear: Center of ear\nnose\ntail_tip"
        keypoints.fill(draft)
        invalid = folder / "broken.yaml"
        invalid.write_text("bodyparts: 123\n", encoding="utf-8")
        self.import_file(invalid, valid=False)
        expect(self.page.get_by_role("alert")).to_be_visible()
        expect(keypoints).to_have_value(draft)
        self.assertEqual(self.app.project()["config"], config)

        self.start_annotation()
        saved = self.app.project()["config"]
        self.assertEqual(saved["keypoints"], [
            {"name": "ear", "definition": "Center of ear"},
            {"name": "nose", "definition": ""},
            {"name": "tail_tip", "definition": ""},
        ])
        self.assertEqual(saved["edges"], [["ear", "nose"]])
        self.page.reload()
        expect(keypoints).to_have_value(draft)
        self.start_annotation()
        edges = self.page.locator("#skeleton-edges line")
        self.app.wait_for_save(lambda: self.page.mouse.click(*self.app.screen_point(15, 12)))
        expect(edges).to_have_count(0)
        self.page.locator("#point-list button").nth(1).click()
        self.app.wait_for_save(lambda: self.page.mouse.click(*self.app.screen_point(70, 45)))
        expect(edges).to_have_count(1)
        self.app.wait_for_save(lambda: self.page.locator("#invisible").click())
        expect(edges).to_have_count(0)
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])

    def test_change_model_and_occlusion_policy_without_running_inference(self):
        from playwright.sync_api import expect

        page = self.page
        estimate = page.locator("#estimate-occluded")
        expect(estimate).not_to_be_checked()
        draft = "left_ear: The subject's own left\nright_ear"
        page.locator("#keypoints").fill(draft)
        page.locator("#provider").select_option("gemini")
        model = page.locator("#model")
        preset = model.select_option(index=1)[0]
        self.assertNotEqual(preset, "__custom__")
        page.locator("#effort").select_option("medium")
        estimate.check()
        self.start_annotation()
        expect(page.locator("#active-model")).to_contain_text(preset)
        saved = self.app.project()["config"]
        self.assertEqual((saved["provider"], saved["model"], saved["effort"]), ("gemini", preset, "medium"))
        self.assertTrue(saved["estimate_occluded"])

        page.get_by_role("button", name="Change model").click()
        expect(model).to_have_value(preset)
        expect(estimate).to_be_checked()
        page.locator("#provider").select_option("openrouter")
        model.select_option("__custom__")
        custom = page.locator("#custom-model")
        custom_id = "laboratory/vision-model"
        custom.fill(custom_id)
        estimate.uncheck()
        self.start_annotation()
        expect(page.locator("#active-model")).to_contain_text(custom_id)
        saved = self.app.project()["config"]
        self.assertEqual((saved["provider"], saved["model"]), ("openrouter", custom_id))
        self.assertFalse(saved.get("estimate_occluded", False))

        page.reload()
        expect(model).to_have_value("__custom__")
        expect(custom).to_have_value(custom_id)
        expect(estimate).not_to_be_checked()
        expect(page.locator("#keypoints")).to_have_value(draft)
        self.assertFalse(self.app.project()["frames"][0]["annotated"])
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])
