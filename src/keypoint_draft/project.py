"""Persistent local projects. Model drafts and human corrections have separate storage."""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .annotate import image_files
from .providers import provider_catalog, validate_model
from .schema import Labels, empty_point, image_path, names_and_definitions


class Conflict(ValueError):
    """A project, image or frame changed since the caller last opened it."""


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def signature(config):
    return hashlib.sha256(_dump(config).encode("utf-8")).hexdigest()


def default_config():
    provider = provider_catalog()[0]
    return {
        "target": "animal", "prompt": "Use the subject's own left and right.",
        "provider": provider["id"], "model": provider["models"][0]["id"], "effort": None,
        "keypoints": [{"name": name, "definition": ""} for name in ("nose", "left_ear", "right_ear")],
    }


def clean_config(data, *, demo):
    if not isinstance(data, dict):
        raise ValueError("Provide annotation settings.")
    def field(key, optional=False):
        value = data.get(key, "")
        if not isinstance(value, str) or (not optional and not value.strip()):
            raise ValueError(f"Enter a {key}.")
        return value.strip()

    points = data.get("keypoints")
    if not isinstance(points, list) or not points or not all(isinstance(point, dict) for point in points):
        raise ValueError("Enter at least one named keypoint.")
    if any(not isinstance(p.get("name"), str) or not isinstance(p.get("definition", ""), str) for p in points):
        raise ValueError("Keypoint names and definitions must be text.")
    names = [p["name"].strip() for p in points]
    names_and_definitions(names)
    provider, model, effort = field("provider"), field("model"), data.get("effort") or None
    if effort is not None and not isinstance(effort, str):
        raise ValueError("Choose a supported reasoning effort.")
    if provider == "mock":
        if not demo or model != "demo" or effort is not None:
            raise ValueError("The offline model is available only in the demo project.")
    else:
        validate_model(provider, model, effort)
    return {
        "target": field("target"), "prompt": field("prompt", optional=True),
        "provider": provider, "model": model, "effort": effort,
        "keypoints": [{"name": name, "definition": p.get("definition", "").strip()} for name, p in zip(names, points)],
    }


def _stamp(path):
    info = path.stat()
    return f"{info.st_size}/{info.st_mtime_ns}/{info.st_ctime_ns}/{info.st_dev}/{info.st_ino}"


def _image_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_size(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1 or image.getexif().get(274, 1) != 1:
            raise ValueError(f"Use a single-frame, orientation-normalized image: {path.name}")
        return image.size


class Project:
    def __init__(self, image_dir, *, demo=False, initial_config=None):
        if not isinstance(image_dir, (str, Path)) or not str(image_dir).strip():
            raise ValueError("Enter an image folder path.")
        self.root = Path(image_dir).expanduser().resolve(strict=True)
        if not self.root.is_dir() or self.root.parent == self.root:
            raise ValueError("Choose a folder containing still images.")
        _, paths = image_files(self.root, None)
        self.directory = self.root.with_name(self.root.name + ".keypoint-draft")
        self.directory.mkdir(exist_ok=True)
        self.db = self.directory / "project.sqlite3"
        self.id = uuid4().hex  # changing projects invalidates requests queued in old tabs
        self.demo = demo
        with self.transaction(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS settings (singleton INTEGER PRIMARY KEY, config TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, stamp TEXT NOT NULL, active INTEGER DEFAULT 1,
                draft TEXT, recipe TEXT, digest TEXT, reviewed INTEGER DEFAULT 0,
                attention INTEGER DEFAULT 0, revision INTEGER DEFAULT 0, UNIQUE(name, stamp))""")
            db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (_dump(initial_config or default_config()),))
            db.execute("""CREATE TABLE IF NOT EXISTS corrections (frame_id INTEGER, target TEXT, edits TEXT NOT NULL,
                          PRIMARY KEY(frame_id, target))""")
            db.execute("UPDATE frames SET active = 0")
            for path in paths:
                name, stamp = path.relative_to(self.root).as_posix(), _stamp(path)
                if db.execute("UPDATE frames SET active=1 WHERE name=? AND stamp=?", (name, stamp)).rowcount:
                    continue
                # Keep corrections when an unchanged image was copied or had its timestamp reset.
                if db.execute("SELECT 1 FROM frames WHERE name=? AND digest IS NOT NULL LIMIT 1", (name,)).fetchone():
                    digest = _image_digest(path)
                    if db.execute("UPDATE frames SET active=1, stamp=? WHERE name=? AND digest=?",
                                  (stamp, name, digest)).rowcount:
                        continue
                db.execute("INSERT INTO frames (name, stamp) VALUES (?, ?)", (name, stamp))

    @contextmanager
    def transaction(self, *, write=False):
        with closing(sqlite3.connect(self.db, timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    @staticmethod
    def config(db):
        return json.loads(db.execute("SELECT config FROM settings WHERE singleton = 1").fetchone()[0])

    def configure(self, data, expected_config=None):
        config = clean_config(data, demo=self.demo)
        with self.transaction(write=True) as db:
            current = self.config(db)
            if expected_config is not None and signature(current) != expected_config:
                raise Conflict("Settings changed in another editor. Reload them before saving.")
            if config != current:
                db.execute("UPDATE settings SET config = ?", (_dump(config),))
                db.execute("UPDATE frames SET reviewed = 0, revision = revision + 1")
        return config

    def state(self):
        with self.transaction() as db:
            config = self.config(db)
            recipe = signature(config)
            frames = []
            for row in db.execute("SELECT id, name, recipe, reviewed, attention FROM frames WHERE active ORDER BY name"):
                annotated = row["recipe"] == recipe
                frames.append({"id": row["id"], "name": row["name"], "annotated": annotated,
                               "reviewed": annotated and bool(row["reviewed"]),
                               "needs_attention": annotated and bool(row["attention"])})
            return {"id": self.id, "image_dir": str(self.root), "project_dir": str(self.directory),
                    "demo": self.demo, "config": config, "config_id": recipe, "frames": frames,
                    "counts": {"all": sum(f["annotated"] for f in frames), "reviewed": sum(f["reviewed"] for f in frames)}}

    @staticmethod
    def row(db, frame_id):
        row = db.execute("SELECT * FROM frames WHERE id=? AND active", (frame_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown image. Reopen its folder to refresh the frame list.")
        return row

    def source(self, row):
        path = image_path(self.root, row["name"])
        if not path.is_file() or _stamp(path) != row["stamp"]:
            raise Conflict(f"The source image changed. Reopen the image folder before continuing: {row['name']}")
        return path

    @staticmethod
    def _merge(record, edits):
        points = record["instances"][0]["keypoints"]
        points.update({name: point for name, point in edits.items() if name in points})
        return any(not p["valid"] or p["x"] is None for p in points.values())

    @staticmethod
    def _edits(db, frame_id, target):
        row = db.execute("SELECT edits FROM corrections WHERE frame_id=? AND target=?", (frame_id, target)).fetchone()
        return json.loads(row[0]) if row else {}

    def _view(self, db, row, config):
        path = self.source(row)
        width, height = _read_size(path)
        annotated = signature(config) == row["recipe"]
        if annotated:
            record = json.loads(row["draft"])
            self._merge(record, self._edits(db, row["id"], config["target"]))
            points = record["instances"][0]["keypoints"]
        else:
            points = {p["name"]: empty_point("unannotated") for p in config["keypoints"]}
        return {"id": row["id"], "name": row["name"], "width": width, "height": height,
                "points": points, "reviewed": annotated and bool(row["reviewed"]), "annotated": annotated,
                "revision": row["revision"], "image_url": f"/api/image/{row['id']}?project_id={self.id}"}

    def frame(self, frame_id):
        with self.transaction() as db:
            return self._view(db, self.row(db, frame_id), self.config(db))

    def submit(self, frame_id, record, config):
        """Install a new provider draft while retaining the latest user corrections."""
        recipe = signature(config)
        with self.transaction(write=True) as db:
            row = self.row(db, frame_id)
            path = self.source(row)
            if signature(self.config(db)) != recipe:
                raise Conflict("Annotation settings changed. Start a run with the current settings.")
            if row["recipe"] == recipe:
                return
            if record["image"] != row["name"]:
                raise ValueError("The model result belongs to another frame.")
            Labels([record], self.root)
            draft = _dump(record)
            digest = record.get("metadata", {}).get("image_sha256") or _image_digest(path)
            attention = self._merge(record, self._edits(db, frame_id, config["target"]))
            db.execute("""UPDATE frames SET draft=?, recipe=?, digest=?, attention=?, reviewed=0, revision=revision+1
                          WHERE id=?""", (draft, recipe, digest, attention, frame_id))

    def edit(self, frame_id, payload):
        with self.transaction(write=True) as db:
            row, config = self.row(db, frame_id), self.config(db)
            self.source(row)
            if type(payload.get("revision")) is not int or payload["revision"] != row["revision"]:
                raise Conflict("The frame changed. Reload it before applying this edit.")
            if row["recipe"] != signature(config):
                raise Conflict("Annotate this frame using the current settings before reviewing it.")
            updated = payload.get("points", {})
            if not isinstance(updated, dict):
                raise ValueError("Provide named point edits.")
            if "reviewed" in payload and type(payload["reviewed"]) is not bool:
                raise ValueError("Reviewed must be true or false.")
            if not updated and "reviewed" not in payload:
                raise ValueError("Choose a point edit or review status.")
            record = json.loads(row["draft"])
            edits = self._edits(db, frame_id, config["target"])
            names = record["instances"][0]["keypoints"]
            for name, point in updated.items():
                if name not in names or not isinstance(point, dict) or not {"x", "y", "visibility"} <= point.keys():
                    raise ValueError("An edited point needs its keypoint name, coordinates, and visibility.")
                edits[name] = {"x": point["x"], "y": point["y"], "visibility": point["visibility"], "valid": True}
            attention = self._merge(record, edits)
            Labels([record], self.root)
            reviewed = payload.get("reviewed", bool(row["reviewed"]))
            if updated:
                db.execute("INSERT OR REPLACE INTO corrections VALUES (?, ?, ?)", (frame_id, config["target"], _dump(edits)))
            db.execute("UPDATE frames SET reviewed=?, attention=?, revision=revision+1 WHERE id=?",
                       (reviewed, attention, frame_id))
            return self._view(db, self.row(db, frame_id), config)

    def export(self, fmt, scope, expected_count=None):
        if scope not in ("all", "reviewed") or fmt not in ("sleap", "deeplabcut"):
            raise ValueError("Choose an export format and frame selection.")
        with self.transaction() as db:
            config = self.config(db)
            recipe = signature(config)
            records = []
            for row in db.execute("SELECT * FROM frames WHERE active AND recipe=? ORDER BY name", (recipe,)):
                if scope == "reviewed" and not row["reviewed"]:
                    continue
                self.source(row)
                record = json.loads(row["draft"])
                self._merge(record, self._edits(db, row["id"], config["target"]))
                records.append(record)
            if expected_count is not None and (type(expected_count) is not int or expected_count != len(records)):
                raise Conflict("The export frame count changed. Refresh the count and export again.")
        if not records:
            raise ValueError("There are no matching annotated frames to export.")
        labels = Labels(records, self.root)
        folder = self.directory / "exports"
        basename = f"{self.root.name}-{scope}-{uuid4().hex[:8]}"
        if fmt == "sleap":
            path = labels.export_sleap(folder / (basename + ".slp"))
        else:
            path = labels.export_deeplabcut(folder / basename, scorer="keypoint_draft")
        return {"path": str(path), "count": len(records)}


def open_demo(parent):
    assets = Path(__file__).with_name("demo")
    images = parent / "frames"
    images.mkdir(parents=True, exist_ok=True)
    for source in sorted((assets / "frames").glob("*.png")):
        if not (images / source.name).exists():
            shutil.copy2(source, images / source.name)
    definitions = json.loads((assets / "keypoints.json").read_text(encoding="utf-8"))
    config = {"target": "mouse", "prompt": "Locate the snout and tail on the mouse.",
              "provider": "mock", "model": "demo", "effort": None,
              "keypoints": [{"name": name, "definition": value} for name, value in definitions.items()]}
    project = Project(images, demo=True, initial_config=config)
    state = project.state()
    if state["config"] == config:
        frames = {frame["name"]: frame for frame in state["frames"]}
        references = json.loads((assets / "reference.json").read_text(encoding="utf-8"))
        for index, record in enumerate(references):
            frame = frames.get(record["image"])
            if frame and not frame["annotated"] and (images / frame["name"]).read_bytes() == (assets / "frames" / frame["name"]).read_bytes():
                if index == 2:
                    record["instances"][0]["keypoints"]["tail_tip"] = empty_point("demo_unplaced")
                project.submit(frame["id"], record, config)
    return project
