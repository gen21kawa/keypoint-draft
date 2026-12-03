"""Verify existing v0.1.2 labels through a complete project upgrade and model switch."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import sleap_io as sio
from PIL import Image

from keypoint_draft.project import Project


def visible(x, y):
    return {"x": x, "y": y, "visibility": "visible", "valid": True}


def make_old_project(root):
    """Write the v0.1.2 table and recipe formats independently of the current writer."""
    root.mkdir()
    image = root / "old.png"
    Image.new("RGB", (24, 12)).save(image)
    config = {
        "target": "white mouse", "prompt": "Use anatomical left.",
        "provider": "openai", "model": "gpt-5.4-mini", "effort": None,
        "keypoints": [{"name": "nose", "definition": ""}, {"name": "ear", "definition": ""}],
    }
    draft = {"image": image.name, "width": 24, "height": 12, "instances": [
        {"id": "animal_1", "keypoints": {"nose": visible(1, 2), "ear": visible(3, 4)}}
    ]}
    encoded = json.dumps(config, ensure_ascii=False, allow_nan=False)
    recipe = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    stat = image.stat()
    stamp = f"{stat.st_size}/{stat.st_mtime_ns}/{stat.st_ctime_ns}/{stat.st_dev}/{stat.st_ino}"
    folder = root.with_name(root.name + ".keypoint-draft")
    folder.mkdir()
    with closing(sqlite3.connect(folder / "project.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE settings (singleton INTEGER PRIMARY KEY, config TEXT NOT NULL);
            CREATE TABLE frames (id INTEGER PRIMARY KEY, name TEXT NOT NULL, stamp TEXT NOT NULL,
                active INTEGER DEFAULT 1, draft TEXT, recipe TEXT, digest TEXT, reviewed INTEGER DEFAULT 0,
                attention INTEGER DEFAULT 0, revision INTEGER DEFAULT 0, UNIQUE(name, stamp));
            CREATE TABLE corrections (frame_id INTEGER, target TEXT, edits TEXT NOT NULL, PRIMARY KEY(frame_id, target));
        """)
        db.execute("INSERT INTO settings VALUES (1, ?)", (encoded,))
        db.execute("""INSERT INTO frames (id,name,stamp,draft,recipe,digest,reviewed,revision)
                      VALUES (1, ?, ?, ?, ?, ?, 1, 2)""",
                   (image.name, stamp, json.dumps(draft), recipe, hashlib.sha256(image.read_bytes()).hexdigest()))
        db.execute("INSERT INTO corrections VALUES (1, ?, ?)", (config["target"], json.dumps({"nose": visible(9, 5)})))


class ProjectCompatibilityTests(unittest.TestCase):
    def test_upgrade_switch_targets_export_manual_and_restore_review(self):
        with tempfile.TemporaryDirectory() as temp:
            images = Path(temp) / "images"
            make_old_project(images)
            project = Project(images)
            original_config = project.state()["config"]
            expected = {"nose": visible(9, 5), "ear": visible(3, 4)}
            frame = project.frame(1)
            self.assertEqual(frame["points"], expected)
            self.assertTrue(frame["reviewed"])
            self.assertTrue(frame["model_current"])
            self.assertEqual(project.state()["counts"], {"all": 1, "reviewed": 1})

            project.configure({**original_config, "model": "different-vision-model"})
            frame = project.frame(1)
            self.assertEqual(frame["points"], expected)
            self.assertTrue(frame["reviewed"])
            self.assertFalse(frame["model_current"])

            project.configure({**original_config, "target": "black mouse"})
            blank = project.frame(1)
            self.assertFalse(blank["annotated"])
            self.assertFalse(blank["model_current"])
            self.assertEqual(project.state()["counts"], {"all": 0, "reviewed": 0})
            manual = project.edit(1, {"revision": blank["revision"], "points": {"nose": visible(6, 7)},
                                      "reviewed": True})
            self.assertFalse(manual["model_current"])
            exported = project.export("sleap", "reviewed", expected_count=1)
            labels = sio.load_slp(str(exported["path"]))
            np.testing.assert_equal(labels[0].user_instances[0].numpy(), [[6, 7], [np.nan, np.nan]])
            self.assertEqual(labels.skeleton.node_names, ["nose", "ear"])

            reopened = Project(images)
            self.assertEqual(reopened.frame(1)["points"]["nose"], visible(6, 7))
            reopened.configure(original_config)
            restored = reopened.frame(1)
            self.assertTrue(restored["model_current"])
            self.assertTrue(restored["reviewed"])
            self.assertEqual(restored["points"], expected)
            self.assertEqual(reopened.state()["counts"], {"all": 1, "reviewed": 1})


if __name__ == "__main__":
    unittest.main()
