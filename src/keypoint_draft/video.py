"""Inspect local videos and extract selected, zero-based frames in presentation order."""

import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock
from imageio_ffmpeg import get_ffmpeg_exe, get_ffmpeg_version


# Select standalone media demuxers by extension. Never follow playlists or remote URLs.
_DEMUXERS = {
    **dict.fromkeys((".mov", ".mp4", ".m4v", ".3gp", ".3g2"), "mov"),
    **dict.fromkeys((".mkv", ".webm"), "matroska"),
    **dict.fromkeys((".mts", ".m2ts", ".ts"), "mpegts"),
    ".avi": "avi", ".mpg": "mpeg", ".mpeg": "mpeg", ".wmv": "asf", ".flv": "flv", ".mxf": "mxf", ".ogv": "ogg",
}
VIDEO_TYPES = frozenset(_DEMUXERS)
_WORKSPACE_SUFFIX = ".keypoint-draft-video"


def sample_indices(total, count):
    if type(total) is not int or type(count) is not int or not 1 <= count <= total:
        raise ValueError("Choose a positive number of frames up to the video's frame count.")
    if count == 1:
        return [(total - 1) // 2]
    steps = count - 1
    return [(i * (total - 1) + steps // 2) // steps for i in range(count)]


def validate_indices(total, indices):
    if not isinstance(indices, list) or not indices:
        raise ValueError("Select at least one video frame.")
    if any(type(i) is not int or not 0 <= i < total for i in indices):
        raise ValueError(f"Frame indices must be whole numbers from 0 to {total - 1}.")
    return sorted(set(indices))


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("Choose a video file.")
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in VIDEO_TYPES:
        raise ValueError("Choose a supported video file such as MP4, MOV, MKV or AVI.")
    return path


def _short(name):
    raw = name.encode()
    return name if len(raw) <= 160 else raw[:128].decode(errors="ignore") + "-" + hashlib.sha256(raw).hexdigest()[:12]


def _workspace(path):
    return path.with_name(_short(path.name) + _WORKSPACE_SUFFIX)


def _name(path, index):
    return f"{_short(path.stem)}-frame-{index:012d}.png"


def _stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino]


def _input_args(path):
    return [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-v", "error", "-xerror",
            "-protocol_whitelist", "file", "-f", _DEMUXERS[Path(path).suffix.lower()], "-i", str(path),
            "-map", "0:V:0", "-an", "-sn", "-dn"]


@lru_cache(maxsize=1)
def _ffmpeg_version():
    match = re.search(r"(\d+)\.(\d+)", get_ffmpeg_version())
    return tuple(map(int, match.groups())) if match else (9, 0)


def _sync_args():
    # Older imageio-ffmpeg wheels use the previous name for timestamp passthrough.
    if _ffmpeg_version() < (5, 1):
        return ("-vsync", "0")
    return ("-fps_mode", "passthrough")


def _decode(args, *, cwd=None):
    result = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise ValueError("Could not decode the video." + (" " + detail[-1][:240] if detail else ""))
    return result.stdout


def _frame_count(path):
    out = _decode([*_input_args(path), *_sync_args(), "-progress", "pipe:1", "-f", "null", "-"])
    frames = re.findall(rb"^frame=\s*(\d+)\s*$", out, re.MULTILINE)
    if not frames or int(frames[-1]) <= 0:
        raise ValueError("The video has no decodable frames.")
    return int(frames[-1])


def _read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def _write(file, value):
    temp = file.with_name(f".{file.name}-{uuid4().hex}")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)


def _version(path):
    space = _workspace(path)
    space.mkdir(exist_ok=True)
    with FileLock(str(space / "inspect.lock")):
        stamp = _stamp(path)
        cache = space / "index.json"
        index = _read(cache) if cache.exists() else {}
        if index.get("stamp") == stamp and re.fullmatch(r"[0-9a-f]{64}", index.get("source_id", "")):
            manifest = space / index["source_id"] / "source.json"
            if manifest.is_file():
                return manifest, stamp
        with path.open("rb") as stream:
            source_id = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = space / source_id / "source.json"
        if not manifest.is_file():
            total = _frame_count(path)
            if _stamp(path) != stamp:
                raise ValueError("The video changed during inspection. Inspect it again.")
            manifest.parent.mkdir(exist_ok=True)
            _write(manifest, {"path": str(path), "source_id": source_id, "total_frames": total, "selected": []})
        if _stamp(path) != stamp:
            raise ValueError("The video changed during inspection. Inspect it again.")
        _write(cache, {"stamp": stamp, "source_id": source_id})
        return manifest, stamp


def inspect_video(path):
    source = _path(path)
    manifest, _ = _version(source)
    return {**_read(manifest), "path": str(source)}


def _selected_version(path, source_id):
    manifest, stamp = _version(path)
    if source_id != manifest.parent.name:
        raise ValueError("The video changed. Inspect it again before selecting frames.")
    return manifest, stamp


def video_origin(root):
    """Return committed image names and their original indices even if the movie is offline."""
    root = Path(root)
    manifest = root.parent / "source.json"
    if (root.name != "frames" or not root.parent.parent.name.endswith(_WORKSPACE_SUFFIX)
            or not re.fullmatch(r"[0-9a-f]{64}", root.parent.name) or not manifest.is_file()):
        return None
    info = _read(manifest)
    if info["source_id"] != root.parent.name:
        raise ValueError("The saved video manifest does not match its frame folder.")
    path = Path(info["path"])
    return {**info, "frames": {_name(path, i): i for i in info["selected"]}}


def verify_video_source(origin):
    """Find the original movie for an export and verify it still has the extracted content."""
    source_id = origin["source_id"]
    try:
        path = _path(origin["path"])
    except (OSError, ValueError):
        raise ValueError("The original video is unavailable. Restore it to its original location.") from None
    stamp = _stamp(path)
    try:
        cached = _read(_workspace(path) / "index.json")
    except (OSError, ValueError):
        cached = {}
    if cached.get("source_id") != source_id or cached.get("stamp") != stamp:
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != source_id:
                raise ValueError("The original video has changed. Restore the version used for these labels.")
    if _stamp(path) != stamp:
        raise ValueError("The original video changed during verification.")
    return path


def _runs(indices):
    """Compress successive arithmetic runs, including contiguous and evenly spaced frames."""
    i = 0
    while i < len(indices):
        first = indices[i]
        if i + 2 < len(indices):
            step = indices[i + 1] - first
            end = i + 2
            while end < len(indices) and indices[end] - indices[end - 1] == step:
                end += 1
            if end >= i + 3:
                expr = f"between(n,{first},{indices[end - 1]})"
                if step != 1:
                    expr += f"*not(mod(n-{first},{step}))"
                yield indices[end - 1], expr
                i = end
                continue
        yield first, f"eq(n,{first})"
        i += 1


def _stage(path, indices, stage):
    runs = list(_runs(indices))

    def expression(start, stop):
        if start + 1 == stop:
            return runs[start][1]
        mid = (start + stop) // 2
        # FFmpeg evaluates only the chosen branch. Each frame checks at most
        # logarithmically many ranges even for a long, irregular selection.
        return f"if(lte(n,{runs[mid - 1][0]}),{expression(start, mid)},{expression(mid, stop)})"

    select = "select='" + expression(0, len(runs)) + "'"
    if len(select) <= 2000:
        filter_args = ["-vf", select]
    else:
        # Loading from a file avoids OS command-line limits. FFmpeg 7 introduced
        # the /option syntax as a replacement for the older filter script option.
        (stage / "selection.txt").write_text(select, encoding="ascii")
        option = "-/filter:v" if _ffmpeg_version() >= (7, 0) else "-filter_script:v"
        filter_args = [option, "selection.txt"]
    pattern = "decoded-%012d.png"
    _decode([*_input_args(path), *filter_args, *_sync_args(), "-frames:v", str(len(indices)), "-start_number", "0",
             "-c:v", "png", "-pix_fmt", "rgb24", "-threads:v", "1", pattern], cwd=stage)
    for seq, index in enumerate(indices):
        output = stage / (pattern % seq)
        if not output.is_file():
            raise ValueError(f"The video ended before selected frame {index}. Inspect it again.")
        output.rename(stage / _name(path, index))


def extract_video(path, source_id, indices):
    source = _path(path)
    manifest, stamp = _selected_version(source, source_id)
    with FileLock(str(manifest.parent / "frames.lock")):
        info = _read(manifest)
        indices = validate_indices(info["total_frames"], indices)
        frames = manifest.parent / "frames"
        frames.mkdir(exist_ok=True)
        missing = [i for i in indices if not (frames / _name(source, i)).is_file()]
        with TemporaryDirectory(prefix=".extract-", dir=manifest.parent) as tmp:
            stage = Path(tmp)
            if missing:
                _stage(source, missing, stage)
            if _stamp(source) != stamp:
                raise ValueError("The video changed during extraction. Inspect it again.")
            for i in missing:
                name = _name(source, i)
                (stage / name).replace(frames / name)
            selected = sorted(set(info["selected"]).union(indices))
            if selected != info["selected"] or info["path"] != str(source):
                _write(manifest, {**info, "path": str(source), "selected": selected})
        return frames


def preview_frame(path, source_id, index):
    source = _path(path)
    manifest, stamp = _selected_version(source, source_id)
    validate_indices(_read(manifest)["total_frames"], [index])
    image = _preview(source, source_id, index)
    if _stamp(source) != stamp:
        raise ValueError("The video changed during preview. Inspect it again.")
    return image


@lru_cache(maxsize=16)
def _preview(source, source_id, index):
    select = f"select='eq(n,{index})',scale='min(640,iw)':'min(640,ih)':force_original_aspect_ratio=decrease"
    data = _decode([*_input_args(source), "-vf", select, *_sync_args(), "-frames:v", "1", "-c:v", "png",
                    "-pix_fmt", "rgb24", "-threads:v", "1", "-f", "image2pipe", "pipe:1"])
    if not data:
        raise ValueError("The selected video frame could not be decoded.")
    return data
