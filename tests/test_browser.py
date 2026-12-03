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
        self.page.goto(first_line.split()[-1])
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
        project = self.page.request.get(self.page.url.split("#")[0].rstrip("/") + "/api/state").json()["project"]
        return self.page.request.get(
            self.page.url.split("#")[0].rstrip("/") + f"/api/frame/{project['frames'][0]['id']}",
            params={"project_id": project["id"]},
        ).json()

    def wait_for_save(self, action):
        with self.page.expect_response(lambda res: "/api/frame/" in res.url and res.request.method == "POST") as result:
            action()
        self.assertTrue(result.value.ok, result.value.text())

    def test_review_reopen_and_export(self):
        import numpy as np
        import pandas as pd
        import sleap_io as sio

        page = self.page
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
