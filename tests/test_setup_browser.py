"""Optional Chrome release checks for setting up a project without model requests."""

import json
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

    def choose_prompt_file(self, path):
        with self.page.expect_file_chooser() as chooser:
            self.page.locator("#import-prompt").click()
        chooser.value.set_files(path)

    def test_import_prompt_draft_edit_and_reopen(self):
        from playwright.sync_api import expect

        page = self.page
        project = self.app.project()
        prompt = page.get_by_label("Annotation prompt", exact=True)
        folder = Path(self.app.temp.name)

        text = "Annotate the white mouse.\nUse the animal’s own left and right."
        plain = folder / "鼠.txt"
        plain.write_text(text, encoding="utf-8")
        self.choose_prompt_file(plain)
        expect(prompt).to_have_value(text)

        structured = folder / "protocol.json"
        instructions = "Locate the tip of the snout.\nTrace the tail to its base."
        structured.write_text(json.dumps({"prompt": instructions, "target": "other animal",
                                          "model": "other-model", "keypoints": ["other-point"]}), encoding="utf-8")
        self.choose_prompt_file(structured)
        expect(prompt).to_have_value(instructions)
        draft = instructions + "\nMark the hidden ear invisible."
        prompt.fill(draft)
        invalid = folder / "broken.json"
        invalid.write_text('{"prompt":', encoding="utf-8")
        self.choose_prompt_file(invalid)
        expect(page.get_by_role("alert")).to_be_visible()
        expect(prompt).to_have_value(draft)
        self.assertEqual(self.app.project()["config"], project["config"])

        with page.expect_response("**/api/settings") as saved:
            page.get_by_role("button", name="Save settings").click()
        self.assertTrue(saved.value.ok, saved.value.text())
        self.assertEqual(self.app.project()["config"], {**project["config"], "prompt": draft})
        self.app.stop_app(self.app.server)
        self.app.start_app()
        page.locator("#image-dir").fill(project["image_dir"])
        page.get_by_role("button", name="Open folder", exact=True).click()
        expect(prompt).to_have_value(draft)
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])

    def test_import_annotation_template_applies_settings_together(self):
        from playwright.sync_api import expect

        page = self.page
        folder = Path(self.app.temp.name)
        project = self.app.project()
        skeleton = folder / "config.yaml"
        skeleton.write_text("bodyparts: [snout, rump, ear]\nskeleton: [[snout, rump], [snout, ear]]\n", encoding="utf-8")
        self.import_file(skeleton)
        page.locator("#estimate-occluded").check()
        page.locator("#api-key").fill("my-session-key")

        template = {
            "keypoint_draft_template": 1, "target": "mouse", "prompt": "Trace the back of the mouse.",
            "keypoints": [{"name": "rump", "definition": "Base of the tail."}, {"name": "snout", "definition": "Nose tip."}],
            "estimate_occluded": False, "report_confidence": True,
            "model": "another-model", "provider": "gemini", "api_key": "file-key",
        }
        file = folder / "template.json"
        file.write_text(json.dumps(template), encoding="utf-8")
        self.choose_prompt_file(file)
        points = "rump: Base of the tail.\nsnout: Nose tip."
        expect(page.locator("#target")).to_have_value(template["target"])
        expect(page.locator("#prompt")).to_have_value(template["prompt"])
        expect(page.locator("#keypoints")).to_have_value(points)
        expect(page.locator("#estimate-occluded")).not_to_be_checked()
        expect(page.locator("#report-confidence")).to_be_checked()
        expect(page.locator("#api-key")).to_have_value("my-session-key")
        self.assertEqual(self.app.project()["config"], project["config"])

        # A duplicate landmark near the end must leave every field in the draft intact.
        invalid = {**template, "target": "another target", "prompt": "other instructions",
                   "keypoints": template["keypoints"] * 2, "estimate_occluded": True, "report_confidence": False}
        file.write_text(json.dumps(invalid), encoding="utf-8")
        self.choose_prompt_file(file)
        expect(page.get_by_role("alert")).to_be_visible()
        expect(page.locator("#keypoints")).to_have_value(points)
        self.start_annotation()
        saved = self.app.project()["config"]
        self.assertEqual(saved, {**project["config"], "target": template["target"], "prompt": template["prompt"],
                                 "keypoints": template["keypoints"], "edges": [["snout", "rump"]],
                                 "report_confidence": True})
        expect(page.locator("#point-list button")).to_have_count(2)
        self.app.stop_app(self.app.server)
        self.app.start_app()
        page.locator("#image-dir").fill(project["image_dir"])
        page.get_by_role("button", name="Open folder", exact=True).click()
        expect(page.locator("#keypoints")).to_have_value(points)
        self.assertEqual(self.app.project()["config"], saved)
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])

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
        self.page.get_by_role("textbox", name="Keypoint 1 definition").fill("Center of ear")
        self.page.get_by_role("button", name="Add keypoint").click()
        self.page.get_by_role("textbox", name="Keypoint 3 name").fill("tail_tip")
        draft = "ear: Center of ear\nnose\ntail_tip"
        self.page.get_by_role("button", name="Edit as text").click()
        expect(keypoints).to_have_value(draft)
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
        toggle = self.page.get_by_role("checkbox", name="Show skeleton")
        before = self.app.frame()
        toggle.uncheck()
        expect(edges).to_have_count(0)
        expect(self.page.locator("#markers g[data-name]")).to_have_count(2)
        self.assertEqual(self.app.frame()["revision"], before["revision"])
        self.assertEqual(self.app.project()["config"]["edges"], saved["edges"])
        toggle.check()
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
        page.get_by_role("button", name="Edit as text").click()
        page.locator("#keypoints").fill(draft)
        page.get_by_role("button", name="Card view").click()
        expect(page.get_by_role("textbox", name="Keypoint 1 name")).to_have_value("left_ear")
        expect(page.get_by_role("textbox", name="Keypoint 1 definition")).to_have_value("The subject's own left")
        page.locator("#provider").select_option("gemini")
        model = page.locator("#model")
        preset = "gemini-3.8-flash"
        model.select_option(preset)
        expect(page.locator("#ready-model-text")).to_have_text("Model selected")
        expect(page.locator("#model-connection-badge")).to_be_hidden()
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
        expect(page.locator("#ready-model-text")).to_have_text("Select model")
        custom_id = "laboratory/vision-model"
        custom.fill(custom_id)
        expect(page.locator("#ready-model-text")).to_have_text("Model selected")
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

    def test_refresh_lists_account_models_in_order_and_preserves_manual_entries(self):
        from playwright.sync_api import expect

        page = self.page
        menu = page.locator("#model")
        effort = page.locator("#effort")
        custom = page.locator("#custom-model")
        default = self.app.project()["config"]["model"]
        choices = [
            {"id": "new-vision", "released": 1767139200, "efforts": ["low", "medium"]},
            {"id": "old-vision", "released": 1704067200, "efforts": []},
            {"id": "undated-vision", "released": None, "efforts": []},
        ]
        calls = []

        def catalog(route):
            calls.append(route.request.post_data_json)
            route.fulfill(json={"source": "live", "models": choices})

        page.route("**/api/models", catalog)
        refresh = page.get_by_role("button", name="Refresh models")
        page.locator("#api-key").fill("synthetic-key")
        self.assertEqual(calls, [])
        refresh.click()
        expect(menu.locator("option")).to_have_text([
            "new-vision · 2025-12-31", "old-vision · 2024-01-01", "undated-vision", "Custom model…",
        ])
        self.assertEqual(calls, [{"provider": "openai", "force": True, "api_key": "synthetic-key"}])
        expect(custom).to_have_value(default)
        menu.select_option("new-vision")
        effort.select_option("medium")
        refresh.click()
        expect(menu).to_have_value("new-vision")
        expect(effort).to_have_value("medium")
        menu.select_option("__custom__")
        custom.fill("private-vision")
        choices.insert(0, {"id": "private-vision", "efforts": ["low"]})
        refresh.click()
        expect(menu.locator("option").first).to_have_attribute("value", "private-vision")
        expect(menu).to_have_value("__custom__")
        expect(custom).to_have_value("private-vision")
        self.start_annotation()
        expect(page.locator("#active-model")).to_contain_text("private-vision")
        page.reload()
        expect(menu).to_have_value("private-vision")
        self.assertEqual(calls[-1], {"provider": "openai", "force": False})
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])

    def test_slow_catalog_cannot_replace_another_provider_or_erase_a_typed_id(self):
        from playwright.sync_api import expect

        page = self.page
        pending = []
        calls = []

        def catalog(route):
            body = route.request.post_data_json
            calls.append(body)
            if body["provider"] == "anthropic" or body.get("force"):
                pending.append(route)
            else:
                route.fulfill(json={"source": "fallback", "models": [], "message": "Enter a key to load this list."})

        page.route("**/api/models", catalog)
        provider = page.locator("#provider")
        menu = page.locator("#model")
        custom = page.locator("#custom-model")
        status = page.locator("#catalog-status")
        with page.expect_request("**/api/models"):
            provider.select_option("anthropic")
        provider.select_option("gemini")
        expect(status).to_have_text("Enter a key to load this list.")
        pending.pop().fulfill(json={"source": "live", "models": [{"id": "wrong-provider"}]})
        expect(menu.locator("option")).to_have_text(["Custom model…"])
        custom.fill("my-gemini-model")
        with page.expect_request("**/api/models"):
            page.get_by_role("button", name="Refresh models").click()
        custom.fill("still-editing-gemini")
        pending.pop().abort()
        expect(status).to_contain_text("Could not refresh")
        expect(custom).to_have_value("still-editing-gemini")
        expect(provider).to_have_value("gemini")
        before_demo = len(calls)
        page.get_by_role("button", name="Try demo").click()
        page.get_by_role("button", name="Setup", exact=True).click()
        expect(provider).to_have_value("mock")
        expect(page.get_by_role("button", name="Refresh models")).to_be_hidden()
        self.assertEqual(len(calls), before_demo)
        self.assertEqual(self.model_requests, [])
        self.assertEqual(self.app.errors, [])
