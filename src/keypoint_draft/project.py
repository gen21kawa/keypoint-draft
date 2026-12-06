"""Persistent local projects. Model drafts and human corrections have separate storage."""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .annotate import image_files
from .providers import DEFAULT_MODELS, validate_model
from .skeleton import validate_edges
from .schema import Labels, empty_point, image_path, names_and_definitions
from .video import video_origin


class Conflict(ValueError):
    """A project, image or frame changed since the caller last opened it."""


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def signature(config):
    return hashlib.sha256(_dump(config).encode("utf-8")).hexdigest()


def default_config():
    return {
        "target": "animal", "prompt": "Use the subject's own left and right.",
        "provider": "openai", "model": DEFAULT_MODELS["openai"], "effort": None,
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
    names = [p["name"] for p in points]
    names_and_definitions(names)
    edges = validate_edges(data.get("edges", []), names)
    estimate_occluded = data.get("estimate_occluded", False)
    if not isinstance(estimate_occluded, bool):
        raise ValueError("Choose whether to estimate occluded keypoints.")
    report_confidence = data.get("report_confidence", False)
    if not isinstance(report_confidence, bool):
        raise ValueError("Choose whether the model should report confidence.")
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
        **({"edges": edges} if edges else {}),
        **({"estimate_occluded": True} if estimate_occluded else {}),
        **({"report_confidence": True} if report_confidence else {}),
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


def model_recipe(config):
    # Connections govern the overlay and exports. Only inference settings identify a model draft.
    return signature({key: value for key, value in config.items() if key != "edges"})


def point_names(config):
    return [point["name"] for point in config["keypoints"]]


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
        origin = video_origin(self.root)
        self.video_source = {k: origin[k] for k in ("path", "total_frames", "source_id")} if origin else None
        self.video_indices = origin["frames"] if origin else {}
        with self.transaction(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS settings (singleton INTEGER PRIMARY KEY, config TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, stamp TEXT NOT NULL, active INTEGER DEFAULT 1,
                draft TEXT, recipe TEXT, digest TEXT, reviewed INTEGER DEFAULT 0,
                attention INTEGER DEFAULT 0, revision INTEGER DEFAULT 0, UNIQUE(name, stamp))""")
            new_project = db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)",
                                     (_dump(initial_config or default_config()),)).rowcount == 1
            db.execute("""CREATE TABLE IF NOT EXISTS model_runs (
                sequence INTEGER PRIMARY KEY, run_id TEXT NOT NULL UNIQUE, frame_id INTEGER NOT NULL,
                provider TEXT NOT NULL, model TEXT NOT NULL, kind TEXT, usd TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS cost_totals (
                singleton INTEGER PRIMARY KEY, total_usd TEXT NOT NULL DEFAULT '0',
                estimated_runs INTEGER NOT NULL DEFAULT 0, unknown_runs INTEGER NOT NULL DEFAULT 0,
                legacy_untracked INTEGER NOT NULL)""")
            db.execute("INSERT OR IGNORE INTO cost_totals (singleton, legacy_untracked) VALUES (1, ?)",
                       (not new_project,))
            db.execute("""CREATE TABLE IF NOT EXISTS corrections (frame_id INTEGER, target TEXT, edits TEXT NOT NULL,
                          PRIMARY KEY(frame_id, target))""")
            db.execute("""CREATE TABLE IF NOT EXISTS point_changes (
                frame_id INTEGER, target TEXT, name TEXT, edit_revision INTEGER NOT NULL DEFAULT 0,
                last_replaced_edit TEXT, PRIMARY KEY(frame_id, target, name))""")
            db.execute("""CREATE TABLE IF NOT EXISTS frame_labels (
                frame_id INTEGER, target TEXT, draft TEXT, recipe TEXT, annotated INTEGER DEFAULT 0,
                attention INTEGER DEFAULT 0, reviewed_names TEXT, PRIMARY KEY (frame_id, target))""")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                config = self.config(db)
                self._restore_legacy(db, config)
                db.execute("INSERT OR IGNORE INTO frame_labels (frame_id, target) SELECT frame_id, target FROM corrections")
                self._refresh_summaries(db, config)
                db.execute("PRAGMA user_version=1")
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
                db.execute("UPDATE frames SET revision = revision + 1")
                self._restore_legacy(db, config)
                if config["target"] != current["target"] or point_names(config) != point_names(current):
                    self._refresh_summaries(db, config)
        return config

    def _restore_legacy(self, db, config):
        # Older projects saved one draft per image. Only a matching recipe proves its target.
        names = _dump(sorted(point_names(config)))
        db.execute("""INSERT INTO frame_labels (frame_id,target,draft,recipe,annotated,attention,reviewed_names)
                      SELECT id, ?, draft, recipe, 1, attention, CASE WHEN reviewed THEN ? END
                      FROM frames WHERE draft IS NOT NULL AND recipe=?
                      ON CONFLICT(frame_id,target) DO UPDATE SET draft=excluded.draft,
                      recipe=excluded.recipe, annotated=1, attention=excluded.attention
                      WHERE frame_labels.draft IS NULL""", (config["target"], names, model_recipe(config)))

    def state(self):
        with self.transaction() as db:
            config = self.config(db)
            frames = []
            names = _dump(sorted(point_names(config)))
            for row in db.execute("""SELECT f.id, f.name, l.annotated, l.reviewed_names, l.attention
                                     FROM frames f LEFT JOIN frame_labels l ON l.frame_id=f.id AND l.target=?
                                     WHERE f.active ORDER BY f.name""", (config["target"],)):
                annotated = bool(row["annotated"])
                frames.append({"id": row["id"], "name": row["name"], "annotated": annotated,
                               "source_frame_idx": self.video_indices.get(row["name"]),
                               "reviewed": annotated and row["reviewed_names"] == names,
                               "needs_attention": annotated and bool(row["attention"])})
            return {"id": self.id, "image_dir": str(self.root), "project_dir": str(self.directory),
                    "demo": self.demo, "video_source": self.video_source, "costs": self._costs(db),
                    "config": config, "config_id": signature(config), "frames": frames,
                    "counts": {"all": sum(f["annotated"] for f in frames), "reviewed": sum(f["reviewed"] for f in frames)}}

    @staticmethod
    def _costs(db):
        totals = dict(db.execute("""SELECT total_usd, estimated_runs, unknown_runs, legacy_untracked
                                    FROM cost_totals WHERE singleton=1""").fetchone())
        totals["legacy_untracked"] = bool(totals["legacy_untracked"])
        last = db.execute("""SELECT kind, usd, frame_id, provider, model
                             FROM model_runs ORDER BY sequence DESC LIMIT 1""").fetchone()
        totals["last_run"] = dict(last) if last else None
        if last and last["kind"] is None:
            totals["last_run"].update(kind="unknown", pending=True)
        return totals

    def begin_cost(self, run_id, frame_id, provider, model):
        """Reserve a potentially billable request before sending it to the provider."""
        self.record_cost(run_id, frame_id, provider, model, None)

    def record_cost(self, run_id, frame_id, provider, model, receipt):
        """Record a run once, including costs for requests that never produced labels."""
        # NULL kind is an open request. A finalized unknown cost is stored as 'unknown'.
        kind, usd = (receipt["kind"], receipt["usd"]) if receipt is not None else (None, None)
        if kind not in (None, "reported", "estimated", "unknown", "demo", "cached", "rejected"):
            raise ValueError("Unknown annotation cost type.")
        if (kind in (None, "unknown")) != (usd is None):
            raise ValueError("The annotation cost does not match its type.")
        amount = Decimal(usd) if usd is not None else Decimal(0)
        if not amount.is_finite() or amount < 0 or (kind in ("demo", "cached", "rejected") and amount != 0):
            raise ValueError("Invalid annotation cost.")
        with self.transaction(write=True) as db:
            previous = db.execute("SELECT kind FROM model_runs WHERE run_id=?", (run_id,)).fetchone()
            if previous is None:
                db.execute("""INSERT INTO model_runs (run_id, frame_id, provider, model, kind, usd)
                              VALUES (?, ?, ?, ?, ?, ?)""", (run_id, frame_id, provider, model, kind, usd))
            elif previous["kind"] is None and kind is not None:
                db.execute("UPDATE model_runs SET kind=?, usd=? WHERE run_id=?", (kind, usd, run_id))
            else:
                return
            # Keep the rollup in the same transaction, so polling the editor does
            # not scan every past request. Money stays decimal at rest and in sums.
            total = Decimal(db.execute("SELECT total_usd FROM cost_totals WHERE singleton=1").fetchone()[0])
            unknown_delta = int(kind in (None, "unknown")) - int(previous is not None)
            db.execute("""UPDATE cost_totals SET total_usd=?, estimated_runs=estimated_runs+?,
                          unknown_runs=unknown_runs+? WHERE singleton=1""",
                       (format(total + amount, "f"), kind == "estimated", unknown_delta))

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
    def _saved(db, frame_id, target):
        return db.execute("SELECT * FROM frame_labels WHERE frame_id=? AND target=?", (frame_id, target)).fetchone()

    @staticmethod
    def _edits(db, frame_id, target):
        row = db.execute("SELECT edits FROM corrections WHERE frame_id=? AND target=?", (frame_id, target)).fetchone()
        return json.loads(row[0]) if row else {}

    def model_current(self, db, row, config):
        saved = self._saved(db, row["id"], config["target"])
        return bool(saved and saved["recipe"] == model_recipe(config))

    def batch_plan(self, expected_config, *, check_sources=False):
        """Snapshot active frame IDs and which still need the selected model draft."""
        with self.transaction() as db:
            config = self.config(db)
            if signature(config) != expected_config:
                raise Conflict("The annotation settings changed. Preview Run all again.")
            recipe = model_recipe(config)
            frames, pending = [], []
            for row in db.execute("""SELECT f.id, f.name, f.stamp, l.recipe
                    FROM frames f LEFT JOIN frame_labels l ON l.frame_id=f.id AND l.target=?
                    WHERE f.active ORDER BY f.name""", (config["target"],)):
                if check_sources:
                    self.source(row)
                frames.append(row["id"])
                if row["recipe"] != recipe:
                    pending.append(row["id"])
            return config, frames, pending

    @staticmethod
    def _points(config, saved, edits):
        draft = json.loads(saved["draft"]) if saved and saved["draft"] else None
        known = draft["instances"][0]["keypoints"].copy() if draft else {}
        known.update(edits)
        names = point_names(config)
        points = {name: known[name] if name in known else empty_point("unannotated") for name in names}
        removed = {}
        for name, point in points.items():
            if "removed_position" in point:
                points[name] = point.copy()
                removed[name] = points[name].pop("removed_position")
        return points, any(name in known for name in names), removed

    def _update_summary(self, db, frame_id, config):
        saved = self._saved(db, frame_id, config["target"])
        points, annotated, _ = self._points(config, saved, self._edits(db, frame_id, config["target"]))
        attention = any(not p["valid"] or p["x"] is None for p in points.values())
        db.execute("UPDATE frame_labels SET annotated=?, attention=? WHERE frame_id=? AND target=?",
                   (annotated, attention, frame_id, config["target"]))

    def _refresh_summaries(self, db, config):
        for row in db.execute("SELECT frame_id FROM frame_labels WHERE target=?", (config["target"],)):
            self._update_summary(db, row["frame_id"], config)

    def _view(self, db, row, config):
        path = self.source(row)
        width, height = _read_size(path)
        saved = self._saved(db, row["id"], config["target"])
        points, annotated, removed = self._points(config, saved, self._edits(db, row["id"], config["target"]))
        current = bool(saved and saved["recipe"] == model_recipe(config))
        if not current or not config.get("report_confidence"):
            # Keep previous positions available for review after changing the model or prompt.
            for point in points.values():
                point.pop("confidence", None)
        return {"id": row["id"], "name": row["name"], "width": width, "height": height,
                "source_frame_idx": self.video_indices.get(row["name"]),
                "removed_points": removed,
                "points": points, "reviewed": bool(annotated and saved and saved["reviewed_names"] == _dump(sorted(points))),
                "annotated": annotated, "model_current": current,
                "revision": row["revision"], "image_url": f"/api/image/{row['id']}?project_id={self.id}"}

    def frame(self, frame_id):
        with self.transaction() as db:
            return self._view(db, self.row(db, frame_id), self.config(db))

    def _replace_edits(self, db, frame_id, config, record, through):
        target = config["target"]
        edits = self._edits(db, frame_id, target)
        predictions = record["instances"][0]["keypoints"]
        newer = {row[0] for row in db.execute("""SELECT name FROM point_changes
                 WHERE frame_id=? AND target=? AND edit_revision>?""", (frame_id, target, through))}
        replaced = []
        for name in point_names(config):
            point = predictions.get(name)
            if (name in edits and name not in newer and point and point.get("valid", True)
                    and point["x"] is not None and point["y"] is not None):
                replaced.append((frame_id, target, name, _dump(edits.pop(name))))
        if replaced:
            db.executemany("""INSERT INTO point_changes (frame_id, target, name, last_replaced_edit)
                           VALUES (?, ?, ?, ?) ON CONFLICT(frame_id, target, name) DO UPDATE SET
                           last_replaced_edit=excluded.last_replaced_edit""", replaced)
            db.execute("UPDATE corrections SET edits=? WHERE frame_id=? AND target=?", (_dump(edits), frame_id, target))
        return len(replaced)

    def submit(self, frame_id, record, config, *, replace_edits_through=None):
        """Apply a fresh or stored draft; an explicit run may replace pre-existing corrections."""
        with self.transaction(write=True) as db:
            row = self.row(db, frame_id)
            path = self.source(row)
            if self.config(db) != config:
                raise Conflict("Annotation settings changed. Run the model with the current settings.")
            saved = self._saved(db, frame_id, config["target"])
            cached = bool(saved and saved["recipe"] == model_recipe(config))
            if cached:
                if replace_edits_through is None:
                    return
                record = json.loads(saved["draft"])
            else:
                if record is None:
                    raise Conflict("The saved model result changed. Run the model again.")
                if record["image"] != row["name"]:
                    raise ValueError("The model result belongs to another frame.")
                Labels([record], self.root)
                db.execute("""INSERT INTO frame_labels (frame_id,target,draft,recipe) VALUES (?,?,?,?)
                              ON CONFLICT(frame_id,target) DO UPDATE SET draft=excluded.draft, recipe=excluded.recipe""",
                           (frame_id, config["target"], _dump(record), model_recipe(config)))
            replaced = 0
            if replace_edits_through is not None:
                replaced = self._replace_edits(db, frame_id, config, record, replace_edits_through)
            if cached and not replaced:
                return
            db.execute("UPDATE frame_labels SET reviewed_names=NULL WHERE frame_id=? AND target=?",
                       (frame_id, config["target"]))
            self._update_summary(db, frame_id, config)
            digest = record.get("metadata", {}).get("image_sha256") or row["digest"] or _image_digest(path)
            db.execute("UPDATE frames SET digest=?, revision=revision+1 WHERE id=?", (digest, frame_id))

    def edit(self, frame_id, payload):
        with self.transaction(write=True) as db:
            row, config = self.row(db, frame_id), self.config(db)
            path = self.source(row)
            if type(payload.get("revision")) is not int or payload["revision"] != row["revision"]:
                raise Conflict("The frame changed. Reload it before applying this edit.")
            updated = payload.get("points", {})
            if not isinstance(updated, dict):
                raise ValueError("Provide named point edits.")
            if "reviewed" in payload and type(payload["reviewed"]) is not bool:
                raise ValueError("Reviewed must be true or false.")
            if not updated and "reviewed" not in payload:
                raise ValueError("Choose a point edit or review status.")
            names = point_names(config)
            edits = self._edits(db, frame_id, config["target"])
            if updated:
                saved = self._saved(db, frame_id, config["target"])
                previous, _, removed = self._points(config, saved, edits)
            for name, point in updated.items():
                if name not in names or not isinstance(point, dict) or not {"x", "y", "visibility"} <= point.keys():
                    raise ValueError("An edited point needs its keypoint name, coordinates, and visibility.")
                edits[name] = {"x": point["x"], "y": point["y"], "visibility": point["visibility"], "valid": True}
                if point["visibility"] == "invisible" and point["x"] is None and point["y"] is None:
                    prior = previous[name]
                    if prior["valid"] and prior["x"] is not None and prior["y"] is not None:
                        edits[name]["removed_position"] = {key: prior[key] for key in ("x", "y", "visibility")}
                    elif name in removed:
                        edits[name]["removed_position"] = removed[name]
            if updated:
                db.execute("INSERT OR REPLACE INTO corrections VALUES (?, ?, ?)", (frame_id, config["target"], _dump(edits)))
                db.executemany("""INSERT INTO point_changes (frame_id,target,name,edit_revision) VALUES (?,?,?,?)
                               ON CONFLICT(frame_id,target,name) DO UPDATE SET edit_revision=excluded.edit_revision""",
                               [(frame_id, config["target"], name, row["revision"] + 1) for name in updated])
            db.execute("INSERT OR IGNORE INTO frame_labels (frame_id,target) VALUES (?,?)", (frame_id, config["target"]))
            view = self._view(db, row, config)
            Labels([self._record(view)], self.root)
            if payload.get("reviewed") and not view["annotated"]:
                raise ValueError("Place or mark a keypoint before accepting the frame.")
            if "reviewed" in payload:
                review = _dump(sorted(names)) if payload["reviewed"] else None
                db.execute("UPDATE frame_labels SET reviewed_names=? WHERE frame_id=? AND target=?",
                           (review, frame_id, config["target"]))
            self._update_summary(db, frame_id, config)
            digest = row["digest"] or _image_digest(path)
            db.execute("UPDATE frames SET digest=?, revision=revision+1 WHERE id=?", (digest, frame_id))
            return self._view(db, self.row(db, frame_id), config)

    @staticmethod
    def _record(view):
        return {"image": view["name"], "width": view["width"], "height": view["height"],
                "instances": [{"id": "animal_1", "keypoints": view["points"]}]}

    def export(self, fmt, scope, expected_count=None):
        if scope not in ("all", "reviewed") or fmt not in ("sleap", "deeplabcut"):
            raise ValueError("Choose an export format and frame selection.")
        with self.transaction() as db:
            config = self.config(db)
            records = []
            for row in db.execute("""SELECT f.* FROM frames f JOIN frame_labels l ON l.frame_id=f.id
                                     WHERE f.active AND l.target=? AND l.annotated ORDER BY f.name""", (config["target"],)):
                view = self._view(db, row, config)
                if scope == "all" or view["reviewed"]:
                    records.append(self._record(view))
            if expected_count is not None and (type(expected_count) is not int or expected_count != len(records)):
                raise Conflict("The export frame count changed. Refresh the count and export again.")
        if not records:
            raise ValueError("There are no matching annotated frames to export.")
        labels = Labels(records, self.root)
        folder = self.directory / "exports"
        basename = f"{self.root.name}-{scope}-{uuid4().hex[:8]}"
        if fmt == "sleap":
            path = labels.export_sleap(folder / (basename + ".slp"), edges=config.get("edges", []))
        else:
            path = labels.export_deeplabcut(folder / basename, scorer="keypoint_draft", edges=config.get("edges", []))
        return {"path": str(path), "count": len(records)}


def demo_frames(parent):
    # v1 stored 256 × 144 sources and their pixel annotations under parent / "frames".
    return parent / "v2" / "frames"


def open_demo(parent):
    assets = Path(__file__).with_name("demo")
    images = demo_frames(parent)
    images.mkdir(parents=True, exist_ok=True)
    for source in sorted((assets / "frames").glob("*.png")):
        if not (images / source.name).exists():
            shutil.copy2(source, images / source.name)
    definitions = json.loads((assets / "keypoints.json").read_text(encoding="utf-8"))
    config = {"target": "mouse", "prompt": "Locate the snout and tail on the mouse.",
              "provider": "mock", "model": "demo", "effort": None,
              "keypoints": [{"name": name, "definition": value} for name, value in definitions.items()],
              "edges": [["nose", "tail_base"], ["tail_base", "tail_tip"]]}
    project = Project(images, demo=True, initial_config=config)
    state = project.state()
    if model_recipe(state["config"]) == model_recipe(config):
        frames = {frame["name"]: frame for frame in state["frames"]}
        references = json.loads((assets / "reference.json").read_text(encoding="utf-8"))
        for index, record in enumerate(references):
            frame = frames.get(record["image"])
            if frame and not frame["annotated"] and (images / frame["name"]).read_bytes() == (assets / "frames" / frame["name"]).read_bytes():
                if index == 2:
                    record["instances"][0]["keypoints"]["tail_tip"] = empty_point("demo_unplaced")
                project.submit(frame["id"], record, state["config"])
    return project
