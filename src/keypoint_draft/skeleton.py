"""Read landmark order and body edges from an uploaded pose skeleton."""

import json
from io import BytesIO
from pathlib import Path

import yaml

from .schema import names_and_definitions


_TEXT_LIMIT = 2 * 1024**2
_SLP_LIMIT = 32 * 1024**2


def max_skeleton_bytes(filename):
    suffix = Path(filename).suffix.lower()
    if suffix == ".slp":
        return _SLP_LIMIT
    if suffix in (".json", ".yaml", ".yml"):
        return _TEXT_LIMIT
    raise ValueError("Choose a SLEAP skeleton (.json, .yaml, .slp) or DeepLabCut config.yaml.")


def _from_sleap(skeleton):
    if isinstance(skeleton, list):
        skeleton = _only_skeleton(skeleton)
    return skeleton.node_names, skeleton.edge_names


def _only_skeleton(skeletons):
    if not isinstance(skeletons, list) or len(skeletons) != 1:
        raise ValueError("Choose a file with one skeleton. Export the desired skeleton separately in SLEAP.")
    return skeletons[0]


def _sleap_json(data):
    from sleap_io.io.skeleton import SkeletonDecoder

    item = json.loads(data)
    if isinstance(item, list):
        item = _only_skeleton(item)
    graph = item.get("nx_graph", item)
    decoder = SkeletonDecoder()
    # The current GUI writer numbers linked nodes separately from edge types.
    # Resolve this encoding explicitly so the decoder keeps the declared order
    # when an isolated node occurs between linked landmarks. Older GUI files
    # use jsonpickle's shared object table for node and edge type references.
    endpoints = [link[key] for link in graph.get("links", []) for key in ("source", "target")]
    if endpoints and all(isinstance(ref, dict) and "py/object" in ref for ref in endpoints):
        by_name = {decoder._decode_node(ref).name: ref for ref in endpoints}
        refs = [entry["id"] for entry in graph["nodes"]]
        ids = {ref["py/id"] for ref in refs if "py/id" in ref}
        if ids == set(range(1, len(by_name) + 1)):
            linked = list(by_name.values())
            graph["nodes"] = [
                {"id": linked[ref["py/id"] - 1] if "py/id" in ref else ref} for ref in refs
            ]
    names, edges = _from_sleap(decoder.decode(graph))
    # Some older writers emitted dangling references for isolated landmarks.
    # Refuse a partial import when the file does not actually contain a name.
    if len(graph["nodes"]) != len(names):
        raise ValueError("The skeleton contains an unresolved landmark. Save it again from SLEAP.")
    for entry in graph["nodes"]:
        ref = entry["id"]
        if "py/id" in ref:
            index = ref["py/id"]
            if (type(index) is not int or not 1 <= index <= len(decoder.decoded_objects)
                    or not hasattr(decoder.decoded_objects[index - 1], "name")):
                raise ValueError("The skeleton contains an unresolved landmark reference.")
    return names, edges


def _slp(data):
    import h5py
    from sleap_io.io.skeleton import SkeletonSLPDecoder

    # Read only the native skeleton metadata. Never load images, referenced videos or external links.
    with h5py.File(BytesIO(data), "r") as file:
        if not isinstance(file.get("metadata", getlink=True), h5py.HardLink):
            raise ValueError("The SLEAP file needs an internal skeleton metadata group.")
        group = file["metadata"]
        if not isinstance(group, h5py.Group) or "json" not in group.attrs:
            raise ValueError("Missing SLEAP skeleton metadata.")
        attribute = group.attrs.get_id("json")
        if attribute.shape != () or h5py.check_string_dtype(attribute.dtype) is None:
            raise ValueError("Invalid SLEAP skeleton metadata.")
        if attribute.get_storage_size() > _TEXT_LIMIT:
            raise ValueError("Export the skeleton separately as JSON in SLEAP.")
        raw = group.attrs["json"]
        if len(raw) > _TEXT_LIMIT:
            raise ValueError("Export the skeleton separately as JSON in SLEAP.")
        metadata = json.loads(raw)
        _only_skeleton(metadata["skeletons"])
        return _from_sleap(SkeletonSLPDecoder().decode(metadata, [n["name"] for n in metadata["nodes"]]))


def _yaml(data):
    from sleap_io.io.skeleton import SkeletonYAMLDecoder

    config = yaml.safe_load(data)
    if not isinstance(config, dict):
        raise ValueError("Expected a SLEAP skeleton or a DeepLabCut project config.yaml.")
    if "multianimalbodyparts" in config and (
        config.get("multianimalproject") is True or not isinstance(config.get("bodyparts"), list)
    ):
        shared = config["multianimalbodyparts"]
        unique = config.get("uniquebodyparts") or []
        if not isinstance(shared, list) or not isinstance(unique, list):
            raise ValueError("DeepLabCut body part fields must be lists of names.")
        return shared + unique, config.get("skeleton") or []
    if "bodyparts" in config:
        return config["bodyparts"], config.get("skeleton") or []
    return _from_sleap(SkeletonYAMLDecoder().decode(config))


def parse_skeleton(filename, data):
    """Return ordered keypoint definitions and edges, without changing a project."""
    limit = max_skeleton_bytes(filename)
    if len(data) > limit:
        raise ValueError(f"File exceeds {limit // 1024**2} MiB. Export a standalone skeleton.")
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".slp":
            names, edges = _slp(data)
        elif suffix == ".json":
            names, edges = _sleap_json(data)
        else:
            names, edges = _yaml(data)
    except (json.JSONDecodeError, UnicodeError, yaml.YAMLError, OSError, TypeError,
            KeyError, IndexError, AttributeError, RuntimeError, OverflowError, UnboundLocalError) as error:
        raise ValueError("Could not read skeleton data. Choose a SLEAP skeleton or DeepLabCut config.yaml.") from error

    if not isinstance(names, list):
        raise ValueError("Expected an ordered list of landmark names.")
    names_and_definitions(names)
    return {
        "keypoints": [{"name": name, "definition": ""} for name in names],
        "edges": validate_edges(edges, names),
    }


def validate_edges(edges, names):
    """Validate body edges against the active landmark names and return JSON pairs."""
    if not isinstance(edges, list):
        raise ValueError("Skeleton edges must be a list of landmark pairs.")
    available = set(names)
    for edge in edges:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or not all(isinstance(name, str) and name in available for name in edge)
                or edge[0] == edge[1]):
            raise ValueError("Each skeleton edge must connect two different landmarks in the file.")
    return [list(edge) for edge in edges]
