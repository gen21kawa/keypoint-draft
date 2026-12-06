"""Optional end-to-end release check. Launches the packaged CLI and drives Chromium."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.environ.get("KEYPOINT_DRAFT_BROWSER_TEST") == "1", "Optional browser release check")
class BrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.demo_dir = Path(self.temp.name) / "demo"
        driver = sync_playwright().start()
        self.addCleanup(driver.stop)
        self.browser = driver.chromium.launch(channel=os.environ.get("KEYPOINT_DRAFT_BROWSER_CHANNEL") or None)
        self.addCleanup(self.browser.close)
        self.page = self.browser.new_page(viewport={"width": 1350, "height": 950})
        # Keep release checks offline, even when provider credentials are configured on the machine.
        # Catalog-specific tests register their own model list responses.
        self.page.route("**/api/models", lambda route: route.abort())
        self.page.set_default_timeout(10000)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.start_app()

    def start_app(self):
        launcher = os.environ.get("KEYPOINT_DRAFT_TEST_LAUNCHER")
        cmd = [launcher] if launcher else [sys.executable, "-m", "keypoint_draft.cli"]
        self.server = subprocess.Popen(
            [*cmd, "--no-browser"], stdout=subprocess.PIPE, text=True,
            env={**os.environ, "KEYPOINT_DRAFT_DEMO_DIR": str(self.demo_dir)},
        )
        self.addCleanup(self.stop_app, self.server)
        first_line = self.server.stdout.readline()
        self.assertIn("http://127.0.0.1:", first_line)
        self.base_url = first_line.split()[-1]
        self.page.goto(self.base_url)

    def open_demo(self):
        self.page.locator("#demo").click()
        self.page.locator("#point-list button").first.wait_for()

    @staticmethod
    def stop_app(process):
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        process.stdout.close()

    def screen_point(self, x, y):
        return self.page.locator("#stage").evaluate(
            "(svg, [x,y]) => { const p = new DOMPoint(x,y).matrixTransform(svg.getScreenCTM()); return [p.x,p.y] }",
            [x, y],
        )

    def frame(self):
        project = self.project()
        return self.page.request.get(
            self.base_url + f"/api/frame/{project['frames'][0]['id']}",
            params={"project_id": project["id"]},
        ).json()

    def project(self):
        return self.page.request.get(self.base_url + "/api/state").json()["project"]

    def wait_for_save(self, action):
        with self.page.expect_response(lambda res: "/api/frame/" in res.url and res.request.method == "POST") as result:
            action()
        self.assertTrue(result.value.ok, result.value.text())

    def test_native_folder_selection_and_cancellation(self):
        from PIL import Image
        from playwright.sync_api import expect

        chosen = Path(self.temp.name).resolve() / "Mäuse & paws #2"
        chosen.mkdir()
        Image.new("RGB", (24, 16)).save(chosen / "frame.png")
        responses = iter(({"status": "selected", "path": str(chosen)}, {"status": "cancelled"}))
        requests = []

        def native_picker(route):
            requests.append(route.request)
            route.fulfill(json=next(responses))

        self.page.route("**/api/folders/choose", native_picker)
        folder_input = self.page.locator("#image-dir")
        expect(folder_input).to_have_value("")
        with self.page.expect_response(lambda res: res.url.endswith("/api/open")) as opened:
            self.page.get_by_role("button", name="Open folder", exact=True).click()
        self.assertTrue(opened.value.ok, opened.value.text())
        expect(folder_input).to_have_value(str(chosen))
        expect(self.page.locator("#settings")).to_be_visible()
        project = self.project()
        self.assertEqual(Path(project["image_dir"]), chosen)
        self.assertEqual([frame["name"] for frame in project["frames"]], ["frame.png"])

        with self.page.expect_response(lambda res: res.url.endswith("/api/folders/choose")):
            self.page.locator("#browse-btn").click()
        expect(self.page.locator("#native-picker-wait")).to_be_hidden()
        expect(self.page.locator("#folder-picker")).to_be_hidden()
        expect(folder_input).to_have_value(str(chosen))
        self.assertEqual(self.project()["id"], project["id"])
        self.assertEqual([req.method for req in requests], ["POST", "POST"])
        self.assertEqual(requests[-1].post_data_json["initial"], str(chosen))
        self.assertEqual(self.errors, [])

    def test_switching_to_in_app_chooser_discards_late_native_result(self):
        from playwright.sync_api import expect

        page = self.page
        native = []
        project_opens = []
        page.route("**/api/folders/choose", lambda route: native.append(route))
        page.on("request", lambda req: project_opens.append(req) if req.url.endswith("/api/open") else None)

        with page.expect_request(lambda req: req.url.endswith("/api/folders/choose")):
            page.locator("#open-btn").click()
        expect(page.locator("#native-picker-wait")).to_be_visible()
        page.locator("#browse-in-app").click()
        expect(page.locator("#folder-picker")).to_be_visible()
        page.locator("#cancel-folder").click()

        with page.expect_event("requestfinished", predicate=lambda req: req.url.endswith("/api/folders/choose")):
            native[0].fulfill(json={"status": "selected", "path": self.temp.name})
        # Allow the browser's response continuation to complete before checking that the form stayed put.
        page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
        expect(page.locator("#image-dir")).to_have_value("")
        self.assertEqual(project_opens, [])
        self.assertIsNone(self.project())
        self.assertEqual(self.errors, [])

    def test_unavailable_native_picker_falls_back_or_accepts_typed_path(self):
        from PIL import Image
        from playwright.sync_api import expect

        page = self.page
        picker_requests = []

        def unavailable_picker(route):
            picker_requests.append(route.request)
            route.fulfill(json={"status": "unavailable"})

        page.route("**/api/folders/choose", unavailable_picker)
        parent = Path(self.temp.name).resolve()
        chosen = parent / "Mouse & paw #2"
        manual = parent / "Manually entered"
        for folder in (chosen, manual):
            folder.mkdir()
            Image.new("RGB", (24, 16)).save(folder / "frame.png")

        folder_input = page.locator("#image-dir")
        chooser = page.locator("#folder-picker")
        expect(folder_input).to_have_value("")
        page.get_by_role("button", name="Open folder", exact=True).click()
        expect(chooser).to_be_visible()
        self.assertIsNone(self.project())

        address = chooser.locator("#folder-path")
        home = Path.home()
        expect(address).to_have_value(str(home))
        if chosen.is_relative_to(home):
            current = home
        else:
            current = Path(chosen.anchor)
            chooser.locator("#folder-location").select_option(str(current))
            expect(address).to_have_value(str(current))
        for name in chosen.relative_to(current).parts:
            chooser.get_by_role("button", name=name, exact=True).click()
            current = current / name
            expect(address).to_have_value(str(current))
        chooser.get_by_role("button", name="Use this folder", exact=True).click()
        expect(chooser).to_be_hidden()
        expect(folder_input).to_have_value(str(chosen))
        expect(page.locator("#settings")).to_be_visible()
        project = self.project()
        self.assertEqual(Path(project["image_dir"]), chosen)
        self.assertEqual([frame["name"] for frame in project["frames"]], ["frame.png"])

        page.locator("#browse-btn").click()
        expect(address).to_have_value(str(chosen))
        chooser.locator("#folder-up").click()
        expect(address).to_have_value(str(parent))
        chooser.locator("#cancel-folder").click()
        expect(chooser).to_be_hidden()
        expect(folder_input).to_have_value(str(chosen))
        self.assertEqual(self.project()["id"], project["id"])

        folder_input.fill(str(manual))
        with page.expect_response(lambda res: res.url.endswith("/api/open")) as opened:
            folder_input.press("Enter")
        self.assertTrue(opened.value.ok, opened.value.text())
        expect(chooser).to_be_hidden()
        self.assertEqual(Path(self.project()["image_dir"]), manual)
        self.assertEqual(len(picker_requests), 2)
        self.assertEqual(self.errors, [])

    def test_start_and_navigate_offline_then_run_only_the_displayed_frame(self):
        from PIL import Image
        from playwright.sync_api import expect

        # Extra images start blank in the offline demo, exactly like a new user folder.
        images = self.demo_dir / "v2" / "frames"
        images.mkdir(parents=True)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (80, 60)).save(images / name)
        requests = []
        self.page.on("request", lambda req: requests.append(req.post_data_json) if req.url.endswith("/api/run") else None)
        self.open_demo()
        page = self.page
        page.get_by_role("button", name="Setup", exact=True).click()
        page.locator("#prompt").fill("Find the mouse nose and tail in the current image.")
        page.get_by_role("button", name="Start annotation").click()
        expect(page.get_by_role("heading", name="Annotate keypoints")).to_be_visible()
        project = self.project()
        first, second = project["frames"][:2]
        self.assertEqual([first["name"], second["name"]], ["a.png", "b.png"])
        page.locator("#frames").select_option(str(second["id"]))
        expect(page.locator("#stage")).to_have_attribute("aria-label", "Editable landmarks on b.png")
        expect(page.get_by_role("button", name="Run model")).to_be_enabled()
        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(30, 20)))
        expect(page.get_by_role("button", name="Change model")).to_be_enabled()
        page.get_by_role("button", name="Change model").click()
        expect(page.locator("#settings")).to_be_visible()
        page.get_by_role("button", name="Start annotation").click()
        expect(page.locator("#frames")).to_have_value(str(second["id"]))
        self.assertEqual(requests, [])
        self.assertFalse(self.project()["frames"][0]["annotated"])
        route = self.base_url + f"/api/frame/{second['id']}"
        params = {"project_id": project["id"]}
        marker = page.locator('#markers [data-name="nose"]')
        run = page.get_by_role("button", name="Run model")
        before = page.request.get(route, params=params).json()
        self.assertAlmostEqual(before["points"]["nose"]["x"], 30, delta=1)
        run.click()
        expect(page.locator("#model-hint")).to_contain_text("Reuses the saved prediction")
        frame = page.request.get(route, params=params).json()
        predicted = frame["points"]["nose"]
        self.assertTrue(frame["model_current"])
        self.assertGreater(abs(predicted["x"] - before["points"]["nose"]["x"]), 2)
        # Matrix translation is the displayed marker's original-image position.
        rendered = marker.evaluate("(node) => { const m = node.transform.baseVal[0].matrix; return [m.e, m.f] }")
        self.assertAlmostEqual(rendered[0], predicted["x"], places=4)
        self.assertAlmostEqual(rendered[1], predicted["y"], places=4)

        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(12, 14)))
        edited = page.request.get(route, params=params).json()
        self.assertAlmostEqual(edited["points"]["nose"]["x"], 12, delta=1)
        with page.expect_response(lambda res: res.request.method == "GET" and res.url.startswith(route + "?")):
            run.click()
        page.wait_for_function("""([x, y]) => {
            const p = document.querySelector('#markers [data-name="nose"]').transform.baseVal[0].matrix;
            return Math.abs(p.e - x) < 0.001 && Math.abs(p.f - y) < 0.001;
        }""", arg=[predicted["x"], predicted["y"]])
        self.assertEqual(page.request.get(route, params=params).json()["points"]["nose"], predicted)
        common = {"project_id": project["id"], "config_id": project["config_id"], "frame_id": second["id"]}
        self.assertEqual(requests, [{**common, "revision": f["revision"]} for f in (before, edited)])
        self.assertFalse(self.project()["frames"][0]["annotated"])
        self.assertEqual(self.errors, [])

    def test_review_filters_apply_to_the_filmstrip_and_frame_menu(self):
        from playwright.sync_api import expect

        self.open_demo()
        page = self.page
        frames = self.project()["frames"]
        tiles = page.locator("#filmstrip button")
        options = page.locator("#frames option")
        page.locator("#filter-unreviewed").click()
        self.wait_for_save(lambda: page.locator("#accept").click())
        expect(tiles).to_have_count(len(frames) - 1)
        expect(options).to_have_count(len(frames) - 1)
        expect(tiles.first).to_have_attribute("aria-current", "true")

        missing = [f for f in frames if f["needs_attention"]]
        self.assertGreater(len(missing), 0)
        page.get_by_role("checkbox", name="Missing or invalid points").check()
        expect(options).to_have_text([f["name"] for f in missing])
        expect(tiles).to_have_count(len(missing))
        expect(tiles.first).to_have_accessible_name(f"{missing[0]['name']}, missing or invalid points")
        tiles.first.click()
        expect(page.locator("#attention")).to_be_checked()
        page.locator("#filter-all").click()
        expect(tiles).to_have_count(len(frames))
        expect(options).to_have_count(len(frames))
        self.assertEqual(self.errors, [])

    def test_run_all_previews_the_whole_project_and_keeps_manual_placements(self):
        from PIL import Image
        from playwright.sync_api import expect

        images = self.demo_dir / "v2" / "frames"
        images.mkdir(parents=True)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (80, 60)).save(images / name)
        page = self.page
        dispatches = []
        page.on("request", lambda req: dispatches.append(req.post_data_json)
                if req.url.endswith("/api/run-all") else None)
        self.open_demo()
        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(12, 14)))
        manual = self.frame()["points"]["nose"]
        needing_attention = sum(f["needs_attention"] for f in self.project()["frames"])
        self.assertLess(needing_attention, 6)
        page.locator("#attention").check()
        expect(page.locator("#frames option")).to_have_count(needing_attention)
        batch = page.locator("#run-all")
        dialog = page.locator("#batch-dialog")
        with page.expect_response("**/api/run-all/preview") as response:
            batch.click()
        preview = response.value.json()
        self.assertEqual([preview[k] for k in ("total", "pending", "current")], [6, 2, 4])
        expect(dialog).to_be_visible()
        page.locator("#cancel-batch").click()
        expect(dialog).to_be_hidden()
        self.assertEqual(dispatches, [])
        self.assertIsNone(self.project()["costs"]["last_run"])

        batch.click()
        page.locator("#confirm-batch").click()
        expect(page.locator("#review-summary")).to_contain_text("6 annotated")
        expect(batch).to_be_enabled()
        self.assertEqual(len(dispatches), 1)
        state = page.request.get(self.base_url + "/api/state").json()
        self.assertEqual((state["job"]["done"], state["job"]["total"]), (2, 2))
        self.assertIsNone(state["job"]["error"])
        self.assertEqual(self.frame()["points"]["nose"], manual)
        batch.click()
        expect(dialog).to_be_visible()
        self.assertFalse(page.locator("#confirm-batch").is_visible()
                         and page.locator("#confirm-batch").is_enabled())
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(self.errors, [])

    def test_confidence_colors_match_saved_predictions_and_clear_after_editing(self):
        from playwright.sync_api import expect

        page = self.page
        self.open_demo()
        legend = page.locator("#confidence-legend")
        run = page.locator("#run-model")
        expect(run).to_be_enabled()
        expect(legend).to_be_hidden()
        initial_colors = page.locator("#point-list .swatch").evaluate_all(
            "nodes => nodes.map(n => getComputedStyle(n).backgroundColor)")
        requests = []
        page.on("request", lambda r: requests.append(r.url) if r.url.endswith("/api/run") else None)
        page.get_by_role("button", name="Setup", exact=True).click()
        checkbox = page.get_by_role("checkbox", name="Report confidence", exact=True)
        expect(checkbox).not_to_be_checked()
        checkbox.check()
        page.get_by_role("button", name="Start annotation").click()
        expect(legend).to_be_visible()

        def score(name):
            return page.locator(f'#point-list [data-name="{name}"] .confidence-value')

        def colors(name):
            row = page.locator(f'#point-list [data-name="{name}"] .swatch')
            marker = page.locator(f'#markers [data-name="{name}"] .marker-dot')
            return row.evaluate("e => getComputedStyle(e).backgroundColor"), marker.evaluate("e => getComputedStyle(e).fill")

        expect(score("nose")).to_have_text("No score")
        self.assertEqual(requests, [])
        run.click()
        expect(page.locator("#model-hint")).to_contain_text("Reuses the saved prediction")
        predicted = self.frame()["points"]
        by_score = {}
        for name, point in predicted.items():
            self.assertAlmostEqual(float(score(name).inner_text()), point["confidence"], delta=0.005)
            swatch, marker = colors(name)
            self.assertEqual(swatch, marker)
            by_score[point["confidence"]] = marker
        self.assertGreater(len(set(by_score.values())), 1)
        page.locator('#point-list [data-name="nose"]').click()
        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(115, 42)))
        expect(score("nose")).to_have_text("No score")
        manual_swatch, manual_marker = colors("nose")
        self.assertEqual(manual_swatch, manual_marker)
        self.assertNotIn(manual_marker, by_score.values())
        page.reload()
        expect(legend).to_be_visible()
        expect(score("nose")).to_have_text("No score")
        self.assertEqual(colors("tail_base")[1], by_score[predicted["tail_base"]["confidence"]])
        page.get_by_role("button", name="Setup", exact=True).click()
        expect(checkbox).to_be_checked()
        checkbox.uncheck()
        page.get_by_role("button", name="Start annotation").click()
        expect(page.locator("#review")).to_be_visible()
        expect(legend).to_be_hidden()
        expect(page.locator("#point-list .confidence-value")).to_have_count(0)
        self.assertEqual(page.locator("#point-list .swatch").evaluate_all(
            "nodes => nodes.map(n => getComputedStyle(n).backgroundColor)"), initial_colors)
        self.assertEqual(len(requests), 1)
        self.assertEqual(self.errors, [])

    def test_zoom_at_pointer_and_selected_point_then_pan_without_editing(self):
        from playwright.sync_api import expect

        page = self.page
        self.open_demo()
        expect(page.locator("#run-model")).to_be_enabled()
        original = self.frame()
        stage = page.locator("#stage")
        stage.scroll_into_view_if_needed()

        def assert_at(pixel, client):
            x, y = self.screen_point(*pixel)
            self.assertAlmostEqual(x, client[0], delta=1.5)
            self.assertAlmostEqual(y, client[1], delta=1.5)

        spot = (original["width"] * 0.72, original["height"] * 0.25)
        cursor = self.screen_point(*spot)
        width = stage.bounding_box()["width"]
        page.mouse.move(*cursor)
        page.mouse.wheel(0, -240)
        page.wait_for_function("w => document.querySelector('#stage').getBoundingClientRect().width > w", arg=width)
        assert_at(spot, cursor)

        # A background drag pans in both axes; the same gesture on a marker would edit it.
        page.mouse.down()
        dest = (cursor[0] - 40, cursor[1] + 30)
        page.mouse.move(*dest, steps=6)
        page.mouse.up()
        assert_at(spot, dest)
        self.assertEqual(self.frame()["revision"], original["revision"])

        page.locator("#zoom-fit").click()
        page.locator("#point-list button").first.click()
        nose = original["points"]["nose"]
        pixel = (nose["x"], nose["y"])
        client = self.screen_point(*pixel)
        # Toolbar zoom keeps the selected landmark on screen even when it is off center.
        page.locator("#zoom-in").click()
        assert_at(pixel, client)
        page.locator("#zoom-in").click()
        assert_at(pixel, client)
        page.locator("#zoom-out").click()
        assert_at(pixel, client)
        target = (nose["x"] + original["width"] * 0.04, nose["y"] - original["height"] * 0.10)
        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(*target)))
        placed = self.frame()["points"]["nose"]
        self.assertAlmostEqual(placed["x"], target[0], delta=0.5)
        self.assertAlmostEqual(placed["y"], target[1], delta=0.5)
        self.assertEqual(self.frame()["points"]["tail_base"], original["points"]["tail_base"])
        self.assertEqual(self.errors, [])

    def test_zoom_to_a_drawn_region_then_return_to_fit(self):
        from playwright.sync_api import expect

        page = self.page
        self.open_demo()
        expect(page.locator("#run-model")).to_be_enabled()
        frame = self.frame()
        stage = page.locator("#stage")
        initial = stage.bounding_box()
        width, height = frame["width"], frame["height"]
        begin = self.screen_point(width * 0.55, height * 0.2)
        end = self.screen_point(width * 0.75, height * 0.4)
        page.keyboard.down("Alt")
        try:
            page.mouse.move(*begin)
            page.mouse.down()
            page.mouse.move(*end, steps=5)
            page.mouse.up()
            enlarged = stage.bounding_box()
            self.assertGreater(enlarged["width"], initial["width"] * 2)
            viewport = page.locator("#viewport").bounding_box()
            center = self.screen_point(width * 0.65, height * 0.3)
            for i, (axis, size) in enumerate([("x", "width"), ("y", "height")]):
                self.assertAlmostEqual(center[i], viewport[axis] + viewport[size] / 2, delta=3)
            page.mouse.dblclick(*center)
            self.assertLess(stage.bounding_box()["width"], enlarged["width"])
        finally:
            page.keyboard.up("Alt")
        page.locator("#zoom-fit").click()
        self.assertAlmostEqual(stage.bounding_box()["width"], initial["width"], delta=1)
        self.assertEqual(self.frame()["revision"], frame["revision"])
        self.assertEqual(self.errors, [])

    def test_right_click_keyboard_and_restore_one_landmark(self):
        from playwright.sync_api import expect

        page = self.page
        self.open_demo()
        points = self.frame()["points"]
        name = "tail_base"
        prior = points[name]
        marker = page.locator('#markers [data-name="tail_base"]')
        row = page.locator('#point-list button[data-name="tail_base"]')
        action = page.locator("#invisible")
        position = self.screen_point(prior["x"], prior["y"])
        self.wait_for_save(lambda: page.mouse.click(*position, button="right"))
        expect(marker).to_have_count(0)
        expect(row).to_have_attribute("aria-pressed", "true")
        expect(action).to_have_text("Restore point")
        self.assertEqual(self.frame()["points"], {**points, name: {"visibility": "invisible", "valid": True,
                                                                   "x": None, "y": None}})
        self.wait_for_save(lambda: page.mouse.click(*position, button="right"))
        expect(marker).to_be_visible()
        self.assertEqual(self.frame()["points"][name]["x"], prior["x"])
        page.keyboard.down("Control")
        try:
            self.wait_for_save(lambda: page.mouse.click(*position))
        finally:
            page.keyboard.up("Control")
        expect(marker).to_have_count(0)
        page.reload()
        row.click()
        expect(action).to_have_text("Restore point")
        page.get_by_label("Show skeleton").uncheck()
        nose = points["nose"]
        page.mouse.click(*self.screen_point(nose["x"], nose["y"]))
        expect(action).to_have_text("Remove point")
        self.wait_for_save(lambda: page.keyboard.press("Delete"))
        expect(page.locator('#markers [data-name="nose"]')).to_have_count(0)
        self.assertIsNone(self.frame()["points"][name]["x"])
        row.click()
        self.wait_for_save(action.click)
        expect(marker).to_be_visible()
        for key in ("Delete", "Backspace"):
            self.wait_for_save(lambda: page.keyboard.press(key))
            expect(marker).to_have_count(0)
            self.wait_for_save(lambda: row.click(button="right"))
            expect(marker).to_be_visible()
        restored = self.frame()["points"][name]
        self.assertEqual([restored[k] for k in ("x", "y", "visibility")],
                         [prior[k] for k in ("x", "y", "visibility")])
        self.assertEqual(self.errors, [])

    def test_review_reopen_and_export(self):
        import numpy as np
        import pandas as pd
        import sleap_io as sio

        page = self.page
        self.open_demo()
        original = self.frame()
        nose = original["points"]["nose"]
        self.assertGreater(original["width"], original["height"])
        page.mouse.move(*self.screen_point(nose["x"], nose["y"]))
        page.mouse.down()
        page.mouse.move(*self.screen_point(1, 1), steps=6)
        self.wait_for_save(page.mouse.up)
        near_edge = self.frame()["points"]["nose"]
        self.assertAlmostEqual(near_edge["x"], 1, delta=0.6)
        self.assertAlmostEqual(near_edge["y"], 1, delta=0.6)
        page.locator("#zoom-in").click()
        page.locator("#point-list button").first.click()
        self.wait_for_save(lambda: page.mouse.click(*self.screen_point(60.25, 70.5)))
        placed = self.frame()["points"]["nose"]
        self.assertAlmostEqual(placed["x"], 60.25, delta=0.6)
        self.assertAlmostEqual(placed["y"], 70.5, delta=0.6)
        page.locator("#point-list button").nth(1).click()
        self.wait_for_save(lambda: page.locator("#invisible").click())
        self.wait_for_save(lambda: page.locator("#accept").click())

        self.stop_app(self.server)
        self.start_app()
        self.open_demo()
        reopened = self.frame()
        self.assertTrue(reopened["reviewed"])
        self.assertEqual(reopened["points"]["nose"], placed)
        self.assertEqual(reopened["points"]["tail_base"]["visibility"], "invisible")
        page.locator("#go-export").click()
        page.locator("input[name=scope][value=reviewed]").check()
        exported = {}
        for fmt in ("sleap", "deeplabcut"):
            page.locator(f"input[name=format][value={fmt}]").check()
            with page.expect_response(lambda res: res.url.endswith("/api/export"), timeout=90000) as result:
                page.locator("#export-submit").click()
            self.assertTrue(result.value.ok, result.value.text())
            response = result.value.json()
            self.assertEqual(response["count"], 1)
            exported[fmt] = Path(response["path"])

        labels = sio.load_slp(str(exported["sleap"]))
        points = labels[0].user_instances[0].numpy()
        np.testing.assert_allclose(points[0], [placed["x"], placed["y"]])
        self.assertTrue(np.isnan(points[1]).all())
        table = pd.read_hdf(next(exported["deeplabcut"].parent.rglob("CollectedData_*.h5")))
        self.assertEqual(len(table), 1)
        np.testing.assert_allclose(table.iloc[0, :2], points[0])
        self.assertTrue(np.isnan(table.iloc[0, 2:4]).all())
        self.assertEqual(self.errors, [])
