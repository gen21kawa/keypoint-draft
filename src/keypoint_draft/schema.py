"""Portable labels and validation in the original, top-left-origin pixel grid."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

VISIBILITY = ("visible", "occluded", "invisible", "unknown")
COORDINATES = {"pixels": None, "normalized_1": 1, "normalized_1000": 1000, "relative_1000": 1000}


def save_json(path, value):
    """Atomically replace a JSON file, so readers always see a complete document."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def names_and_definitions(keypoints):
    if not isinstance(keypoints, (dict, list, tuple)) or not keypoints:
        raise ValueError("Supply an ordered list of keypoints or a name-to-definition dictionary")
    if any(not isinstance(k, str) or not k.strip() for k in keypoints) or len(set(keypoints)) != len(keypoints):
        raise ValueError("Keypoint names must be unique non-empty strings")
    definitions = dict(keypoints) if isinstance(keypoints, dict) else dict.fromkeys(keypoints, "")
    if any(not isinstance(d, str) for d in definitions.values()):
        raise ValueError("Anatomical definitions must be strings")
    return definitions


def json_object(text):
    """Accept surrounding prose or a JSON code fence. Reject ambiguous duplicate keys/objects."""
    def unique(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("Duplicate JSON member")
        return obj

    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object")
    obj, end = json.JSONDecoder(object_pairs_hook=unique).raw_decode(text[start:])
    if "{" in text[start + end:] or "[" in text[:start]:
        raise ValueError("Expected one JSON object")
    return obj


def empty_point(reason):
    return {"x": None, "y": None, "visibility": "unknown", "valid": False, "error": reason}


def normalize_point(point, transform, *, estimate_occluded=False, report_confidence=False):
    if not isinstance(point, dict) or not {"x", "y", "visibility"} <= point.keys():
        return empty_point("missing_fields")
    visibility = point["visibility"]
    if visibility not in VISIBILITY:
        return empty_point("unknown_visibility")
    x, y = point["x"], point["y"]
    inferred = estimate_occluded and visibility == "occluded" and (x, y) != (None, None)
    if visibility == "visible" or inferred:
        width, height = transform["sent_size"]
        unit = COORDINATES[transform["coordinates"]]
        xmax, ymax = (unit, unit) if unit else (width - 1, height - 1)
        if not number(x) or not number(y) or not (0 <= x <= xmax and 0 <= y <= ymax):
            return empty_point("invalid_coordinates")
        if transform["coordinates"] == "relative_1000":
            if x > unit * (width - 1) / width or y > unit * (height - 1) / height:
                return empty_point("outside_pixel_centers")
            # The exact last center can round just beyond the edge on conversion.
            x, y = min(width - 1, x * width / unit), min(height - 1, y * height / unit)
        elif unit:
            x, y = x * (width - 1) / unit, y * (height - 1) / unit
        left, top, right, bottom = transform["crop"]
        # Pillow samples resized pixels at their centers in the source rectangle.
        x = left + (x + 0.5) * (right - left) / width - 0.5
        y = top + (y + 0.5) * (bottom - top) / height - 0.5
    elif x is not None or y is not None:
        return empty_point("coordinates_for_nonvisible_point")
    result = {"x": x, "y": y, "visibility": visibility, "valid": True}
    # Keep usable coordinates when the requested score is missing or malformed.
    confidence = point.get("confidence") if report_confidence else None
    if number(confidence) and 0 <= confidence <= 1 and (x is not None or confidence == 0):
        result["confidence"] = confidence
    return result


def parse_points(text, names, image_id, instance_id, transform, *, estimate_occluded=False, report_confidence=False):
    try:
        body = json_object(text)
        if body.get("image") != image_id or body.get("instance_id") != instance_id:
            raise ValueError("image_or_instance_mismatch")
        proposed = body.get("keypoints")
        if not isinstance(proposed, dict) or set(proposed).difference(names):
            raise ValueError("unexpected_keypoints")
    except (ValueError, TypeError, AttributeError) as error:
        return {name: empty_point("invalid_response") for name in names}, "invalid_response", str(error)
    points = {name: normalize_point(proposed[name], transform, estimate_occluded=estimate_occluded,
                                    report_confidence=report_confidence) if name in proposed
              else empty_point("missing_keypoint") for name in names}
    status = "ok" if all(p["valid"] for p in points.values()) else "invalid_points"
    return points, status, None


def image_path(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Expected a relative image path: {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image escapes its root: {name!r}")
    return path


class Labels:
    """A list of portable frame records. image_root resolves their relative image names."""

    def __init__(self, records, image_root="."):
        self.records = records
        self.image_root = Path(image_root).resolve()
        if not isinstance(records, list):
            raise ValueError("Labels must be a JSON list of frame records")
        frames = set()
        for record in records:
            name, w, h = record["image"], record["width"], record["height"]
            image_path(self.image_root, name)
            if name in frames or any(type(n) is not int or n <= 0 for n in (w, h)):
                raise ValueError(f"Duplicate frame or invalid dimensions: {name}")
            frames.add(name)
            instances = record["instances"]
            if not isinstance(instances, list) or not instances:
                raise ValueError(f"Expected instances in {name}")
            ids = [inst["id"] for inst in instances]
            if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(f"Invalid or duplicate instance in {name}")
            for inst in instances:
                points = inst["keypoints"]
                if not isinstance(points, dict):
                    raise ValueError("Expected a keypoint mapping")
                names_and_definitions(list(points))
                for key, p in points.items():
                    if not isinstance(p, dict) or not {"x", "y", "visibility"} <= p.keys():
                        raise ValueError(f"Incomplete point {key} in {name}")
                    valid = p.get("valid", True)
                    vis = p["visibility"]
                    xy = p["x"], p["y"]
                    confidence = p.get("confidence")
                    if type(valid) is not bool or vis not in VISIBILITY:
                        raise ValueError(f"Invalid visibility/validity for {key}")
                    if confidence is not None and (not number(confidence) or not 0 <= confidence <= 1):
                        raise ValueError(f"Invalid confidence for {key}")
                    if valid and (vis == "visible" or (vis == "occluded" and xy != (None, None))):
                        if not all(map(number, xy)) or not (0 <= xy[0] <= w-1 and 0 <= xy[1] <= h-1):
                            raise ValueError(f"Out-of-bounds point {key} in {name}")
                    elif xy != (None, None) or (not valid and vis != "unknown"):
                        raise ValueError(f"Inconsistent missing point {key} in {name}")
                    p.setdefault("valid", True)

    @classmethod
    def load(cls, path, *, image_root="."):
        return cls(read_json(path), image_root)

    def save(self, path):
        save_json(path, self.records)

    def export_deeplabcut(self, destination, **options):
        from .export import export_deeplabcut
        return export_deeplabcut(self.records, self.image_root, destination, **options)

    def export_sleap(self, destination, **options):
        from .export import export_sleap
        return export_sleap(self.records, self.image_root, destination, **options)
