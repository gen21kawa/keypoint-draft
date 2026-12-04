"""Choose visually diverse, representative video frames using small local image features."""

import numpy as np

from .video import _decode, _input_args, _sync_args, sample_indices


_THUMB_SIZE = 20
_MAX_CANDIDATES = 512
_MAX_CLUSTERS = 128


def _thumbnails(path, total, n):
    # FFmpeg's n is the presentation-order frame index; selected_n is zero before
    # the first selection. This expression picks floor(i * (total-1)/(n-1))
    # without listing hundreds of timestamps or depending on nominal FPS.
    selection = f"select=eq(n\\,floor(selected_n*{total - 1}/{n - 1}))"
    filters = f"{selection},scale={_THUMB_SIZE}:{_THUMB_SIZE}:flags=area"
    command = [*_input_args(path), "-vf", filters, *_sync_args(), "-frames:v", str(n),
               "-threads:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    data = _decode(command)
    dimensions = _THUMB_SIZE * _THUMB_SIZE * 3
    if len(data) != n * dimensions:
        raise ValueError("Could not read the video frames for visual selection. Reopen the video and retry.")
    return np.frombuffer(data, dtype=np.uint8).reshape(n, dimensions)


def _representatives(thumbs, count):
    """Deterministic farthest-first seeds, then Lloyd k-means on flattened RGB thumbnails."""
    features = thumbs.astype(np.float32)
    features -= features.mean(axis=0)
    norms = np.einsum("ij,ij->i", features, features)
    seeds = []
    seed = int(norms.argmin())
    closest = np.full(len(features), np.inf)
    for _ in range(count):
        seeds.append(seed)
        delta = features - features[seed]
        distances = np.einsum("ij,ij->i", delta, delta)
        np.minimum(closest, distances, out=closest)
        seed = int(closest.argmax())
        if closest[seed] == 0:
            break

    centers = features[seeds]
    labels = None
    for _ in range(8):
        # The constant per-frame squared norm can be omitted for finding its nearest center.
        distances = np.einsum("ij,ij->i", centers, centers) - 2 * (features @ centers.T)
        assigned = distances.argmin(axis=1)
        if np.array_equal(assigned, labels):
            break
        labels = assigned
        for group in range(len(centers)):
            members = features[labels == group]
            if len(members):
                centers[group] = members.mean(axis=0)

    representatives = []
    for group, center in enumerate(centers):
        members = np.flatnonzero(labels == group)
        if len(members):
            delta = features[members] - center
            distances = np.einsum("ij,ij->i", delta, delta)
            tied = members[distances == distances.min()]
            representatives.append(int(tied[(len(tied) - 1) // 2]))
    return representatives


def diverse_indices(path, total, count):
    """Select exactly count original frame indices, in chronological order."""
    evenly_spaced = sample_indices(total, count)
    if count == total:
        return evenly_spaced
    candidates = min(total, max(96, min(count * 8, _MAX_CANDIDATES)))
    thumbs = _thumbnails(path, total, candidates)
    if np.all(thumbs == thumbs[0]):
        return evenly_spaced
    positions = _representatives(thumbs, min(count, _MAX_CLUSTERS))
    selected = {index * (total - 1) // (candidates - 1) for index in positions}
    # Very large requests or repeated images can leave fewer distinct groups
    # than requested. Spread the remaining selections through the recording.
    missing = count - len(selected)
    if missing:
        available = [index for index in evenly_spaced if index not in selected]
        selected.update(available[i] for i in sample_indices(len(available), missing))
    return sorted(selected)
