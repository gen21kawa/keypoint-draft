"""Export original-pixel training labels for DeepLabCut and SLEAP."""

import csv
import os
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .schema import Labels, image_path
from .video import verify_video_source, video_origin


def _inputs(records, image_root, edges):
    labels = Labels(records, image_root)
    names = dict.fromkeys(
        name for frame in records for inst in frame["instances"] for name in inst["keypoints"]
    )
    if not names:
        raise ValueError("Export needs at least one frame and keypoint")
    edges = [list(edge) for edge in edges]
    if any(len(edge) != 2 or edge[0] == edge[1] or any(n not in names for n in edge) for edge in edges):
        raise ValueError("Each skeleton edge must connect two different, defined keypoints")
    paths = []
    for frame in records:
        path = image_path(labels.image_root, frame["image"])
        with Image.open(path) as image:
            if image.size != (frame["width"], frame["height"]):
                raise ValueError(f"Image dimensions differ from labels for {frame['image']}")
            if image.getexif().get(274, 1) != 1 or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Export expects a single, pre-oriented frame: {frame['image']}")
        paths.append(path)
    return list(names), edges, paths


def _source_video(records, image_root):
    origin = video_origin(image_root)
    if origin is None:
        return None
    if any(frame["image"] not in origin["frames"] for frame in records):
        raise ValueError("An image has no source video frame number. Reopen the video to check its selection.")
    if len({(frame["width"], frame["height"]) for frame in records}) != 1:
        raise ValueError("A single training video needs matching dimensions for all its labeled frames.")
    return origin


def _coordinates(instance, names, *, with_visibility=False):
    values = []
    for name in names:
        point = instance["keypoints"].get(name)
        if point and point["valid"] and point["x"] is not None:
            xy = (point["x"], point["y"])
        else:
            xy = (float("nan"), float("nan"))
        if with_visibility:
            xy += (bool(point and point["valid"] and point["visibility"] == "visible"),)
        values.append(xy)
    return values


def export_deeplabcut(records, image_root, destination, *, scorer="keypoint_draft", edges=()):
    """Create a new single-animal DLC project. Return its config.yaml path."""
    import pandas as pd
    import yaml
    from imageio_ffmpeg import get_ffmpeg_exe

    names, edges, paths = _inputs(records, image_root, edges)
    if any(len(frame["instances"]) != 1 for frame in records):
        raise ValueError("A single-animal DLC project requires exactly one target per image")
    if not scorer or scorer in (".", "..") or any(c in scorer for c in "/\\:\x00"):
        raise ValueError("The scorer must be a single filename component")
    destination = Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(f"Choose a new DLC project directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for frame, path in zip(records, paths):
        groups[(frame["width"], frame["height"])].append((frame, path))
    origin = _source_video(records, image_root)
    if origin:
        source = verify_video_source(origin)
        if source.stem in ("", ".", ".."):
            raise ValueError("Choose a video with a named filename stem for DeepLabCut.")
    padding = len(str(origin["total_frames"] - 1)) if origin else 6
    columns = pd.MultiIndex.from_product([[scorer], names, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    video_sets = {}
    with TemporaryDirectory(dir=destination.parent) as temp:
        project = Path(temp) / "project"
        for folder in ("videos", "labeled-data", "training-datasets", "dlc-models-pytorch"):
            (project / folder).mkdir(parents=True)
        with (project / "frame-map.csv").open("w", newline="", encoding="utf8") as stream:
            mapping = csv.writer(stream)
            mapping.writerow(["image", "instance", "labeled_frame", "video", "frame_idx"])
            for (width, height), group in groups.items():
                stem = source.stem if origin else f"frames_{width}x{height}"
                folder = Path("labeled-data", stem)
                (project / folder).mkdir()
                video = source if origin else Path("videos", stem + ".avi")
                video_sets[str(destination / video)] = {"crop": f"0, {width}, 0, {height}"}
                rows, index = [], []
                for i, (frame, path) in enumerate(group):
                    frame_idx = origin["frames"][frame["image"]] if origin else i
                    target = folder / f"img{frame_idx:0{padding}d}.png"
                    with Image.open(path) as image:
                        image.convert("RGB").save(project / target)
                    inst = frame["instances"][0]
                    rows.append([v for xy in _coordinates(inst, names) for v in xy])
                    index.append(target.parts)
                    mapping.writerow([frame["image"], inst["id"], target.as_posix(), video.as_posix(), frame_idx])
                data = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=columns, dtype=float)
                prefix = project / folder / f"CollectedData_{scorer}"
                data.to_hdf(str(prefix) + ".h5", key="df_with_missing", mode="w", format="fixed")
                data.to_csv(str(prefix) + ".csv")
                if not origin:
                    # Each AVI indexes exactly the exported PNGs, with no scaling or chroma loss.
                    subprocess.run([
                        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-framerate", "1",
                        "-i", str(project / folder / "img%06d.png"), "-c:v", "ffv1",
                        "-pix_fmt", "bgr0", str(project / video),
                    ], check=True)
        config = {
            "Task": "keypoint_draft", "scorer": scorer, "date": date.today().strftime("%b%d"),
            "project_path": str(destination), "engine": "pytorch", "multianimalproject": False,
            "video_sets": video_sets, "bodyparts": names, "skeleton": edges,
            "TrainingFraction": [0.8], "iteration": 0, "default_net_type": "resnet_50",
            "default_augmenter": "albumentations", "dotsize": 6, "skeleton_color": "black",
            "alphavalue": 0.7, "colormap": "rainbow", "pcutoff": 0.6,
        }
        (project / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
        if origin:
            verify_video_source(origin)
        project.rename(destination)
    return destination / "config.yaml"


def _selected_sleap_video(origin, paths, records):
    import numpy as np
    import sleap_io as sio
    from sleap_io.io.video_reading import VideoBackend

    # Give the native embedding writer a sparse reader over the exact displayed
    # PNGs, indexed as the movie. No seek, scaling or second video decode.
    by_index = {origin["frames"][record["image"]]: path for record, path in zip(records, paths)}
    shape = (origin["total_frames"], records[0]["height"], records[0]["width"], 3)

    class SelectedFrameReader(VideoBackend):
        @property
        def shape(self):
            return shape

        def _read_frame(self, frame_idx):
            with Image.open(by_index[frame_idx]) as image:
                return np.asarray(image.convert("RGB"))

    source = sio.Video(filename=origin["path"], open_backend=False,
                       backend_metadata={"type": "MediaVideo", "shape": shape, "grayscale": False})
    filename = str(paths[0])
    return sio.Video(filename=filename, backend=SelectedFrameReader(filename, grayscale=False), source_video=source)


def export_sleap(records, image_root, destination, *, edges=()):
    """Write editable SLEAP user instances and embed all input frames in a new SLP."""
    import numpy as np
    import sleap_io as sio
    from sleap_io.io.slp import embed_frames

    names, edges, paths = _inputs(records, image_root, edges)
    destination = Path(destination).absolute()
    if destination.suffix.lower() != ".slp":
        raise ValueError("Choose a .slp filename")
    if destination.exists():
        raise FileExistsError(f"Choose a new SLEAP labels file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    skeleton = sio.Skeleton(nodes=names.copy(), edges=edges)
    tracks = {inst["id"]: sio.Track(name=inst["id"]) for frame in records for inst in frame["instances"]}
    with TemporaryDirectory(dir=destination.parent) as temp:
        frames = []
        origin = _source_video(records, image_root)
        movie = _selected_sleap_video(origin, paths, records) if origin else None
        for i, (frame, path) in enumerate(zip(records, paths)):
            if movie is not None:
                video = movie
                frame_idx = origin["frames"][frame["image"]]
            else:
                frame_idx = 0
                # Independent stills can differ in dimensions. Keep their original image references.
                source = sio.Video.from_filename([str(path)], grayscale=False, plugin="imageio")
                with Image.open(path) as image:
                    if image.mode in ("L", "RGB"):
                        video = source
                    else:
                        # Use the same RGB conversion as annotation, including for CMYK and palette images.
                        converted = Path(temp) / f"{i}.png"
                        image.convert("RGB").save(converted)
                        video = sio.Video.from_filename(
                            [str(converted)], grayscale=False, source_video=source, plugin="imageio"
                        )
            instances = [
                sio.Instance.from_numpy(np.array(_coordinates(inst, names, with_visibility=True)), skeleton=skeleton,
                                        track=tracks[inst["id"]])
                for inst in frame["instances"]
            ]
            frames.append(sio.LabeledFrame(video=video, frame_idx=frame_idx, instances=instances))
        labels = sio.Labels(frames, skeletons=[skeleton], tracks=list(tracks.values()))
        staged = Path(temp) / destination.name
        if movie is not None:
            labels.provenance["source_video_sha256"] = origin["source_id"]
        if any(v.source_video is not None for v in labels.videos):
            # Embed the displayed pixels while retaining the original image or movie as the source.
            images_file = str(Path(temp) / "embedded.h5")
            embed_frames(images_file, labels, [(lf.video, lf.frame_idx) for lf in frames], verbose=False, plugin="imageio")
            sio.save_slp(labels, str(staged), embed=None, verbose=False)
        else:
            sio.save_slp(labels, str(staged), embed=True, embed_inplace=True, verbose=False, plugin="imageio")
        # Install atomically without replacing an edited labels file.
        os.link(staged, destination)
    return destination
