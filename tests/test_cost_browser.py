"""Optional browser check for per-run and project costs across the editor workflow."""

import os
import unittest
from pathlib import Path

import test_browser
from keypoint_draft.project import open_demo


@unittest.skipUnless(os.environ.get("KEYPOINT_DRAFT_BROWSER_TEST") == "1", "Optional browser release check")
class CostBrowserTests(unittest.TestCase):
    def test_saved_cost_updates_on_run_and_follows_the_open_project(self):
        from PIL import Image
        from playwright.sync_api import expect

        app = test_browser.BrowserTests()
        self.addCleanup(app.doCleanups)
        app.setUp()
        project = open_demo(app.demo_dir)
        frame = project.state()["frames"][0]
        project.record_cost("prior-run", frame["id"], "openrouter", "vision-test",
                            {"kind": "reported", "usd": "0.000031"})
        page = app.page
        app.open_demo()
        total = page.locator(".project-cost:visible")
        last_run = page.locator("#last-run-cost")
        expect(total).to_have_text("Project total $0.000031 USD")
        expect(last_run).to_contain_text("$0.000031 USD (provider-reported)")
        expect(last_run).to_contain_text(frame["name"] + " · vision-test")

        page.get_by_role("button", name="Run model").click()
        expect(last_run).to_contain_text("$0.00 USD (saved prediction)")
        expect(total).to_have_text("Project total $0.000031 USD")
        page.get_by_role("button", name="Export", exact=True).click()
        expect(total).to_have_text("Project total $0.000031 USD")

        page.get_by_role("button", name="Setup", exact=True).click()
        other = Path(app.temp.name) / "other images"
        other.mkdir()
        Image.new("RGB", (16, 16)).save(other / "frame.png")
        page.locator("#image-dir").fill(str(other))
        page.get_by_role("button", name="Open folder", exact=True).click()
        expect(total).to_have_text("Project total $0.00 USD")
        page.get_by_role("button", name="Start annotation").click()
        expect(last_run).to_be_hidden()

        app.stop_app(app.server)
        app.start_app()
        app.open_demo()
        expect(total).to_have_text("Project total $0.000031 USD")
        expect(last_run).to_contain_text("$0.00 USD (saved prediction)")
        self.assertEqual(app.errors, [])
