"""Loopback-only browser API and the single annotation worker."""

import os
import sqlite3
import subprocess
from io import BytesIO
from pathlib import Path
from threading import Lock, RLock, Thread
from urllib.parse import urlsplit
from uuid import uuid4

from filelock import FileLock, Timeout
from flask import Flask, jsonify, request, send_file
from PIL import Image

from .annotate import Annotator
from .catalog import ModelCatalog
from .folders import list_folders
from .native_folder import NativePickerUnavailable, choose_native_folder, choose_native_video
from .project import Conflict, Project, demo_frames, open_demo, signature
from .providers import provider_catalog
from .skeleton import max_skeleton_bytes, parse_skeleton
from .video import extract_video, inspect_video, preview_frame, sample_indices


def create_app(*, demo_dir=None):
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    demo_home = Path(demo_dir or os.environ.get("KEYPOINT_DRAFT_DEMO_DIR") or Path.home() / ".keypoint-draft" / "demo")
    lock = RLock()
    picker_lock = Lock()
    project = None
    keys = {}
    catalog = ModelCatalog()
    idle_job = {"running": False, "done": 0, "total": 0, "error": None, "frame_id": None,
                "mode": None, "id": None, "stopping": False, "stopped": False}
    job = dict(idle_job)
    batch_preview = None

    @app.before_request
    def local_requests():
        try:
            host = urlsplit("//" + request.host)
            _ = host.port  # rejects malformed ports
        except ValueError:
            return jsonify(error="Invalid host."), 403
        if host.hostname not in ("127.0.0.1", "localhost", "::1") or host.username or host.password or host.path:
            return jsonify(error="Use the local editor address printed by the launcher."), 403
        origin = request.headers.get("Origin")
        if origin and origin != request.host_url.rstrip("/"):
            return jsonify(error="Open the local editor directly."), 403
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="Cross-site requests are disabled."), 403
        if request.endpoint == "import_skeleton" and request.method == "POST":
            if request.mimetype != "application/octet-stream":
                return jsonify(error="Select a skeleton file."), 415
            request.max_content_length = max_skeleton_bytes(request.args.get("name", ""))
        elif request.method == "POST" and not request.is_json:
            return jsonify(error="Use an application/json request."), 415

    @app.after_request
    def local_response(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(Conflict)
    def stale(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(ValueError)
    @app.errorhandler(OSError)
    @app.errorhandler(sqlite3.Error)
    @app.errorhandler(Image.DecompressionBombError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    def payload():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("Provide a JSON object.")
        return data

    def selected(project_id):
        if project is None or project.id != project_id:
            raise Conflict("The active project changed. Reload the editor.")
        return project

    def idle():
        if job["running"]:
            raise Conflict("Wait for the current annotation run to finish.")

    def state():
        with lock:
            return {"project": project.state() if project else None, "job": dict(job)}

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/demo-preview.png")
    def demo_preview():
        return send_file(Path(__file__).with_name("demo") / "frames" / "mouse-1.png")

    @app.get("/api/providers")
    def providers():
        return jsonify(provider_catalog())

    @app.post("/api/models")
    def models():
        data = payload()
        provider = data.get("provider")
        if not isinstance(provider, str):
            raise ValueError("Choose a model provider.")
        entered = data.get("api_key")
        if entered is not None and not isinstance(entered, str):
            raise ValueError("The API key must be text.")
        force = data.get("force", False)
        if not isinstance(force, bool):
            raise ValueError("The refresh setting must be true or false.")
        with lock:
            key = (entered or "").strip() or keys.get(provider)
        return jsonify(catalog.list_models(provider, key, force=force))

    @app.errorhandler(413)
    def large_upload(error):
        if request.endpoint == "settings":
            return jsonify(error="Project settings exceed 1 MiB. Shorten the prompt or keypoint definitions."), 413
        return jsonify(error="File is too large. Choose a standalone skeleton or a smaller project file."), 413

    @app.post("/api/skeleton")
    def import_skeleton():
        return jsonify(parse_skeleton(request.args.get("name", ""), request.get_data(cache=False)))

    @app.get("/api/folders")
    def browse_folders():
        return jsonify(list_folders(request.args.get("path"), video=request.args.get("kind") == "video"))

    @app.post("/api/videos/choose")
    @app.post("/api/folders/choose")
    def system_folder():
        initial = payload().get("initial")
        if initial is not None and (not isinstance(initial, str) or "\x00" in initial):
            raise ValueError("Provide an initial folder path as text.")
        with lock:
            idle()
        # Other tabs and local requests remain usable while a desktop dialog is open.
        if not picker_lock.acquire(blocking=False):
            return jsonify(status="unavailable")
        try:
            picker = choose_native_video if request.path == "/api/videos/choose" else choose_native_folder
            path = picker(initial)
        except NativePickerUnavailable:
            return jsonify(status="unavailable")
        finally:
            picker_lock.release()
        if path is None:
            return jsonify(status="cancelled")
        return jsonify(status="selected", path=path)

    @app.get("/api/state")
    def read_state():
        return jsonify(state())

    @app.post("/api/video/inspect")
    def inspect_source():
        return jsonify(inspect_video(payload().get("path")))

    @app.get("/api/video/preview")
    def video_preview():
        index = request.args.get("frame", type=int)
        image = preview_frame(request.args.get("path"), request.args.get("source_id"), index)
        return send_file(BytesIO(image), mimetype="image/png")

    def check_previous(data):
        if "previous_project_id" in data and data["previous_project_id"] != (project.id if project else None):
            raise Conflict("The active project changed. Choose the source again.")

    @app.post("/api/video/open")
    def open_video():
        nonlocal project
        data = payload()
        with lock:
            idle()
            check_previous(data)
            previous = project
        # A long decode must leave the current editor responsive. Publish the
        # new project only after the complete selection is available on disk.
        source = inspect_video(data.get("path"))
        if source["source_id"] != data.get("source_id"):
            raise Conflict("The video changed. Inspect it again before choosing frames.")
        method = data.get("method")
        if method == "exact":
            indices = data.get("indices")
        elif method == "resume":
            indices = source["selected"]
        elif method == "uniform":
            indices = sample_indices(source["total_frames"], data.get("count"))
        elif method == "diverse":
            from .video_selection import diverse_indices
            indices = diverse_indices(source["path"], source["total_frames"], data.get("count"))
        elif method == "all":
            indices = list(range(source["total_frames"]))
        else:
            raise ValueError("Choose how to select video frames.")
        folder = extract_video(source["path"], source["source_id"], indices)
        with lock:
            idle()
            if project is not previous:
                raise Conflict("The active project changed. Reopen the video to use its saved selection.")
            project = Project(folder)
            job.update(idle_job)
            return jsonify(state())

    @app.post("/api/open")
    @app.post("/api/demo")
    def open_project():
        nonlocal project
        data = payload()
        with lock:
            idle()
            check_previous(data)
            path = data.get("image_dir")
            folder = Path(path).expanduser().resolve() if isinstance(path, str) else None
            if request.path == "/api/demo" or folder == demo_frames(demo_home).resolve():
                project = open_demo(demo_home)
            else:
                project = Project(path, demo=folder == (demo_home / "frames").resolve())
            job.update(idle_job)
            return jsonify(state())

    @app.post("/api/settings")
    def settings():
        data = payload()
        with lock:
            idle()
            active = selected(data.get("project_id"))
            key = data.get("api_key")
            if key is not None and not isinstance(key, str):
                raise ValueError("The API key must be text.")
            config = active.configure(data.get("config"), data.get("config_id"))
            if key and key.strip():
                keys[config["provider"]] = key.strip()
            return jsonify(state())

    @app.get("/api/frame/<int:frame_id>")
    def frame(frame_id):
        with lock:
            return jsonify(selected(request.args.get("project_id")).frame(frame_id))

    @app.get("/api/image/<int:frame_id>")
    def pixels(frame_id):
        with lock:
            active = selected(request.args.get("project_id"))
            with active.transaction() as db:
                path = active.source(active.row(db, frame_id))
        # Use the same pixel raster for the browser, the model, and the exported training frames.
        output = BytesIO()
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1 or image.getexif().get(274, 1) != 1:
                raise ValueError(f"Use a single-frame, orientation-normalized image: {path.name}")
            image.convert("RGB").save(output, format="PNG")
        output.seek(0)
        return send_file(output, mimetype="image/png")

    @app.post("/api/frame/<int:frame_id>")
    def save_frame(frame_id):
        data = payload()
        with lock:
            return jsonify(selected(data.get("project_id")).edit(frame_id, data))

    def annotate_frame(active, config, frame_id, key, start_revision):
        run_id = uuid4().hex

        def begin_cost():
            active.begin_cost(run_id, frame_id, config["provider"], config["model"])

        def record_cost(receipt):
            active.record_cost(run_id, frame_id, config["provider"], config["model"], receipt)

        with active.transaction() as db:
            if active.config(db) != config:
                raise Conflict("The settings changed in another editor. Select the model again.")
            row = active.row(db, frame_id)
            path = active.source(row)
            cached = active.model_current(db, row, config)
        record = None
        if cached:
            if start_revision is None:  # The batch leaves matching frames and their reviews intact.
                return
            record_cost({"kind": "cached", "usd": "0"})
        else:
            engine = Annotator(provider=config["provider"], model=config["model"], reasoning_effort=config["effort"],
                               api_key=key, cache_dir=active.directory / "cache")
            definitions = {p["name"]: p["definition"] for p in config["keypoints"]}
            labels = engine.annotate([path], animal=config["target"], keypoints=definitions,
                                     instructions=config["prompt"], image_root=active.root,
                                     estimate_occluded=config.get("estimate_occluded", False),
                                     report_confidence=config.get("report_confidence", False),
                                     on_send=begin_cost, on_cost=record_cost)
            record = labels.records[0]
        active.submit(frame_id, record, config, replace_edits_through=start_revision)

    def worker(active, config, frames, key, start_revision, project_lock):
        try:
            for frame_id in frames:
                with lock:
                    if job["stopping"]:
                        break
                    job["frame_id"] = frame_id
                annotate_frame(active, config, frame_id, key, start_revision)
                with lock:
                    job["done"] += 1
        except Exception as error:
            # Worker failures are returned to the initiating editor without logging request payloads.
            message = str(error) or type(error).__name__
            if key:
                message = message.replace(key, "[redacted]")
            with lock:
                job["error"] = message
        finally:
            with lock:
                job.update(running=False, stopped=job["stopping"] and job["done"] < job["total"] and not job["error"],
                           stopping=False)
                project_lock.release()

    def start_job(active, config, frames, mode, start_revision=None):
        """Called under the app lock. A second server may also have this project open."""
        if not frames:
            job.update(idle_job, mode=mode, id=uuid4().hex)
            return jsonify(state())
        project_lock = FileLock(active.directory / "annotation.lock", thread_local=False)
        try:
            project_lock.acquire(timeout=0)
        except Timeout:
            raise Conflict("Another editor is running the model on this project.") from None
        job.update(idle_job, running=True, total=len(frames), frame_id=frames[0], mode=mode, id=uuid4().hex)
        thread = Thread(target=worker, args=(active, config, frames, keys.get(config["provider"]),
                                             start_revision, project_lock), name="keypoint-draft-annotation", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            project_lock.release()
            job.update(idle_job)
            raise
        return jsonify(state())

    @app.post("/api/run")
    def run():
        data = payload()
        with lock:
            idle()
            active = selected(data.get("project_id"))
            frame_id = data.get("frame_id")
            if type(frame_id) is not int or data.get("mode", "one") != "one":
                raise ValueError("Run model requires one selected frame.")
            with active.transaction() as db:
                row = active.row(db, frame_id)
                active.source(row)
                start_revision = row["revision"]
                if "revision" in data and (type(data["revision"]) is not int or data["revision"] != start_revision):
                    raise Conflict("The frame changed. Check the updated points before running the model.")
                config = active.config(db)
                if data.get("config_id") != signature(config):
                    raise Conflict("The annotation settings changed. Reload them before running the model.")
            return start_job(active, config, [frame_id], "one", start_revision)

    @app.post("/api/run-all/preview")
    def preview_all():
        nonlocal batch_preview
        data = payload()
        with lock:
            idle()
            active = selected(data.get("project_id"))
            config_id = data.get("config_id")
            _, frames, pending = active.batch_plan(config_id)
            token = uuid4().hex
            batch_preview = (token, active.id, config_id, frames, pending)
            return jsonify(total=len(frames), pending=len(pending), current=len(frames) - len(pending), token=token)

    @app.post("/api/run-all")
    def run_all():
        nonlocal batch_preview
        data = payload()
        with lock:
            idle()
            active = selected(data.get("project_id"))
            config_id, token = data.get("config_id"), data.get("token")
            if not token:
                raise ValueError("Preview the batch before starting Run all.")
            if batch_preview is None or batch_preview[:3] != (token, active.id, config_id):
                raise Conflict("This batch preview is out of date. Preview Run all again.")
            config, frames, pending = active.batch_plan(config_id, check_sources=True)
            if batch_preview[3:] != (frames, pending):
                raise Conflict("The batch frame list changed. Preview Run all again.")
            batch_preview = None
            return start_job(active, config, pending, "all")

    @app.post("/api/run-all/stop")
    def stop_all():
        data = payload()
        with lock:
            selected(data.get("project_id"))
            if job["mode"] != "all" or job["id"] != data.get("job_id"):
                raise Conflict("This batch is no longer active.")
            if job["running"]:
                job["stopping"] = True
            return jsonify(state())

    @app.post("/api/export")
    def export():
        data = payload()
        with lock:
            active = selected(data.get("project_id"))
        try:
            result = active.export(data.get("format"), data.get("scope"), data.get("expected_count"))
        except (RuntimeError, subprocess.SubprocessError) as error:
            return jsonify(error=f"The export failed: {error}"), 400
        return jsonify(result)

    return app
