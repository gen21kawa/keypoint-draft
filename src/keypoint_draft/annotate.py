"""Draft original-raster landmarks with a resumable per-image cache."""

import hashlib
import json
import os
from io import BytesIO
from pathlib import Path

from filelock import FileLock
from PIL import Image

from . import providers
from .video import video_origin
from .prompts import protocol
from .schema import COORDINATES, Labels, names_and_definitions, parse_points, read_json, save_json

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def cache_key(context, prompt, schema):
    recipe = {**context, "prompt": prompt, "schema": schema}
    return sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode())


def image_files(images, image_root):
    """Explicit image lists resolve against image_root. A directory supplies its own root."""
    single = isinstance(images, (str, Path))
    root = Path(image_root).resolve() if image_root is not None else None
    items = [Path(images)] if single else [Path(p) for p in images]
    if root is not None:
        items = [root / p for p in items]
    if single and items[0].is_dir():
        directory = items[0].resolve()
        root = root or directory
        origin = video_origin(directory)
        if origin:
            items = [directory / name for name in origin["frames"]]
        else:
            items = []
            for folder, dirs, files in os.walk(directory):
                base = Path(folder)
                dirs[:] = [name for name in dirs if not (
                    (name.endswith(".keypoint-draft-video") and (base / name / "index.json").is_file()) or
                    (name.endswith(".keypoint-draft") and (base / name / "project.sqlite3").is_file())
                )]
                items.extend(base / name for name in files if Path(name).suffix.lower() in IMAGE_TYPES and (base / name).is_file())
            items.sort()
    if not items:
        raise ValueError("No input images")
    paths = [p.resolve(strict=True) for p in items]
    if root is None:
        root = paths[0].parent if len(paths) == 1 else Path.cwd().resolve()
    if len(set(paths)) != len(paths) or any(not p.is_relative_to(root) for p in paths):
        raise ValueError("Supply unique images under one image_root")
    return root, paths


def prepare_image(path, crop, max_side, coordinates):
    original = path.read_bytes()
    with Image.open(BytesIO(original)) as image:
        if getattr(image, "n_frames", 1) != 1 or image.getexif().get(274, 1) != 1:
            raise ValueError(f"Supply an orientation-normalized, single-frame image: {path}")
        width, height = image.size
        box = (0, 0, width, height) if crop is None else tuple(crop)
        if (len(box) != 4 or any(type(v) is not int for v in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("Crop must be an in-bounds (left, top, right, bottom) integer box")
        view = image.crop(box).convert("RGB")
        if max_side and max(view.size) > max_side:
            factor = max_side / max(view.size)
            size = tuple(max(1, round(v * factor)) for v in view.size)
            view = view.resize(size, Image.Resampling.LANCZOS)
        out = BytesIO()
        view.save(out, format="PNG")
    transform = {"original_size": [width, height], "crop": list(box), "sent_size": list(view.size),
                 "coordinates": coordinates, "encoding": "RGB PNG", "resample": "LANCZOS",
                 "max_side": max_side, "padding": None, "orientation": "original raster"}
    return sha256(original), out.getvalue(), transform


def fixture(image_id, instance_id, names, transform, *, report_confidence=False):
    points = {}
    for name in names:
        seed = hashlib.sha256(f"{image_id}/{instance_id}/{name}".encode()).digest()
        width, height = transform["sent_size"]
        unit = COORDINATES[transform["coordinates"]]
        xmax, ymax = (width-1, height-1) if unit is None else (unit, unit)
        visible = seed[0] % 5 != 0
        points[name] = {"visibility": "visible" if visible else "unknown", "confidence": None,
                        "x": xmax * seed[1]/255 if visible else None,
                        "y": ymax * seed[2]/255 if visible else None}
        if report_confidence:
            points[name]["confidence"] = round(seed[3] / 255, 2) if visible else 0
    raw = {"image": image_id, "instance_id": instance_id, "keypoints": points}
    return json.dumps(raw), {"returned_model": "mock"}


def demo_prediction(image_id, instance_id, definitions, transform, *, report_confidence=False):
    """Replay landmark coordinates on the four bundled illustrations."""
    original_size = transform["original_size"]
    reference = Path(__file__).parent / "demo" / "reference.json"
    if reference.is_file() and transform["crop"] == [0, 0, *original_size]:
        for frame in read_json(reference):
            reference_size = [frame["width"], frame["height"]]
            if frame["image"] != Path(image_id).name or original_size not in (reference_size, [256, 144]):
                continue
            points = frame["instances"][0]["keypoints"]
            if all(name in points for name in definitions) and transform["coordinates"] == "pixels":
                # The legacy 256 × 144 drawings have the same pixel-center geometry.
                # Replay the reference in the coordinates of the raster the model sees.
                if transform["sent_size"] != reference_size:
                    for point in points.values():
                        for axis, sent, reference_length in zip(("x", "y"), transform["sent_size"], reference_size):
                            if point[axis] is not None:
                                point[axis] = (point[axis] + 0.5) * sent / reference_length - 0.5
                body = {"image": image_id, "instance_id": instance_id,
                        "keypoints": {name: points[name] for name in definitions}}
                if report_confidence:
                    # Illustrative scores spanning the legend on the bundled mouse drawings.
                    for name, score in (("nose", 0.95), ("tail_base", 0.65), ("tail_tip", 0.25)):
                        if name in body["keypoints"]:
                            body["keypoints"][name]["confidence"] = score
                return json.dumps(body), {"returned_model": "demo"}
    return fixture(image_id, instance_id, definitions, transform, report_confidence=report_confidence)


class Annotator:
    """Annotate one named subject per image. Credentials live only in process memory."""

    def __init__(self, model, provider="openai", reasoning_effort=None, *, api_key=None,
                 coordinates=None, max_side=1024, cache_dir=".keypoint-draft"):
        provider = "anthropic" if provider == "claude" else provider
        self.effort = reasoning_effort or None
        providers.validate_model(provider, model, self.effort)
        # Gemini grounds positions on a normalized grid. Claude uses the pixel grid it sees.
        # A 1024-pixel default edge also fits within the standard Claude vision tier.
        is_gemini = provider == "gemini" or (provider == "openrouter" and model.startswith("google/gemini"))
        self.coordinates = coordinates or ("normalized_1000" if is_gemini else "pixels")
        if self.coordinates not in ("pixels", "normalized_1", "normalized_1000"):
            raise ValueError("Choose pixel, normalized_1, or normalized_1000 coordinates.")
        if max_side is not None and (type(max_side) is not int or max_side <= 0):
            raise ValueError("max_side must be a positive integer.")
        self.provider, self.model, self.max_side = provider, model, max_side
        self.api_key = api_key
        self.cache = Path(cache_dir)

    def annotate(self, images, animal, keypoints, *, image_root=None, target=None, instructions="",
                 instance_id="animal_1", crop=None, estimate_occluded=False, report_confidence=False,
                 on_send=None, on_cost=None):
        definitions = names_and_definitions(keypoints)
        if any(not isinstance(v, str) or not v.strip() for v in (animal, instance_id)):
            raise ValueError("The subject and instance ID must be non-empty strings.")
        if not isinstance(instructions, str):
            raise ValueError("The annotation prompt must be text.")
        if not isinstance(estimate_occluded, bool):
            raise ValueError("The occluded keypoint setting must be true or false.")
        if not isinstance(report_confidence, bool):
            raise ValueError("The confidence setting must be true or false.")
        root, paths = image_files(images, image_root)
        self.cache.mkdir(parents=True, exist_ok=True)
        records = []
        for path in paths:
            image_id = path.relative_to(root).as_posix()
            digest, image_bytes, transform = prepare_image(path, crop, self.max_side, self.coordinates)
            shared_schema = self.provider == "anthropic" or (
                self.provider == "openrouter" and self.model.startswith("anthropic/"))
            args = (image_id, instance_id, animal, target, definitions, transform)
            options = {"instructions": instructions, "shared_schema": shared_schema, "estimate_occluded": estimate_occluded}
            mode = "required" if report_confidence else "off"
            prompt, schema = protocol(*args, **options, confidence_mode=mode)
            context = {"provider": self.provider, "model": self.model, "reasoning_effort": self.effort,
                       "image": image_id, "image_sha256": digest, "sent_sha256": sha256(image_bytes),
                       "transform": transform}
            if report_confidence:
                context["report_confidence"] = True
            key = cache_key(context, prompt, schema)
            cache_file = self.cache / (key + ".json")
            with FileLock(str(self.cache / (key + ".lock"))):
                saved = cache_file
                if not report_confidence and not saved.is_file():
                    legacy_prompt, legacy_schema = protocol(*args, **options, confidence_mode="legacy_optional")
                    legacy_key = cache_key(context, legacy_prompt, legacy_schema)
                    saved = self.cache / (legacy_key + ".json")
                if saved.is_file():
                    records.append(read_json(saved))
                    if on_cost:
                        on_cost({"kind": "cached", "usd": "0"})
                    continue
                if self.provider == "mock":
                    text, metadata = demo_prediction(image_id, instance_id, definitions, transform,
                                                     report_confidence=report_confidence)
                    if on_cost:
                        on_cost({"kind": "demo", "usd": "0"})
                else:
                    text, metadata = providers.infer(
                        provider=self.provider, model=self.model, reasoning_effort=self.effort,
                        api_key=self.api_key, prompt=prompt, image_bytes=image_bytes, schema=schema,
                        on_send=on_send, on_response=on_cost,
                    )
                points, status, _ = parse_points(text, definitions, image_id, instance_id, transform,
                                                 estimate_occluded=estimate_occluded, report_confidence=report_confidence)
                width, height = transform["original_size"]
                record = {"image": image_id, "width": width, "height": height,
                          "instances": [{"id": instance_id, "keypoints": points}],
                          "metadata": {**metadata, "provider": self.provider, "model": self.model,
                                       "reasoning_effort": self.effort, "cache_key": key,
                                       "image_sha256": digest, "status": status, "estimate_occluded": estimate_occluded}}
                if report_confidence:
                    record["metadata"]["report_confidence"] = True
                save_json(cache_file, record)
                records.append(record)
        return Labels(records, root)
