import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import h5py
import sleap_io as sio

from keypoint_draft.skeleton import max_skeleton_bytes, parse_skeleton, validate_edges


class SkeletonTests(unittest.TestCase):
    def assert_schema(self, result, names, edges):
        self.assertEqual(result, {
            "keypoints": [{"name": name, "definition": ""} for name in names],
            "edges": edges,
        })

    def test_native_gui_writers_preserve_landmark_order_and_only_body_edges(self):
        names = ["nose", "isolated: center", "left_ear", "tail"]
        edges = [["tail", "left_ear"], ["left_ear", "nose"]]
        skel = sio.Skeleton(
            name="Mouse", nodes=names.copy(), edges=[tuple(pair) for pair in edges],
            symmetries=[("nose", "tail")],
        )
        with tempfile.TemporaryDirectory() as temp:
            for suffix in (".json", ".yaml", ".slp"):
                path = Path(temp) / ("mouse" + suffix)
                with self.subTest(suffix=suffix):
                    if suffix == ".slp":
                        sio.save_slp(sio.Labels(skeletons=[skel]), path, verbose=False)
                    else:
                        # SLEAP's Save Skeleton action passes a list to this writer.
                        sio.save_skeleton([skel], path)
                    self.assert_schema(parse_skeleton(path.name, path.read_bytes()), names, edges)

    def test_legacy_gui_template_with_shared_node_and_edge_type_references(self):
        def node(name):
            return {"py/object": "sleap.skeleton.Node", "py/state": {"py/tuple": [name, 1.0]}}

        edge_type = {"py/reduce": [{"py/type": "sleap.skeleton.EdgeType"}, {"py/tuple": [1]}]}
        graph = {
            "graph": {"name": "Mouse"},
            "nodes": [{"id": {"py/id": n}} for n in (4, 1, 2)],
            "links": [
                {"source": node("ear"), "target": node("nose"), "type": edge_type},
                {"source": {"py/id": 2}, "target": node("tail"), "type": {"py/id": 3}},
            ],
        }
        result = parse_skeleton("template.JSON", json.dumps({"nx_graph": graph}).encode())
        self.assert_schema(result, ["tail", "ear", "nose"], [["ear", "nose"], ["nose", "tail"]])
        graph["nodes"][0]["id"] = {"py/id": 99}
        with self.assertRaisesRegex(ValueError, "unresolved"):
            parse_skeleton("broken.json", json.dumps(graph).encode())

    def test_deeplabcut_project_configs(self):
        single = b"bodyparts: [right_ear, nose, left_ear]\nskeleton: [[nose, left_ear], [nose, right_ear]]"
        result = parse_skeleton("config.yaml", single)
        self.assert_schema(result, ["right_ear", "nose", "left_ear"], [["nose", "left_ear"], ["nose", "right_ear"]])
        multi = (
            b"multianimalproject: true\nbodyparts: MULTI!\nindividuals: [mouse1, mouse2]\n"
            b"multianimalbodyparts: [tail, nose]\nuniquebodyparts: [marker]\nskeleton: [[nose, tail]]"
        )
        self.assert_schema(parse_skeleton("config.yml", multi), ["tail", "nose", "marker"], [["nose", "tail"]])
        self.assert_schema(parse_skeleton("config.yaml", b"bodyparts: [nose]"), ["nose"], [])

    def test_invalid_or_ambiguous_imports_raise_value_error(self):
        for filename, data in (
            ("empty.json", b"[]"),
            ("two.json", b"[{}, {}]"),
            ("two.yaml", b"a: {nodes: [{name: x}]}\nb: {nodes: [{name: y}]}"),
            ("invalid.slp", b"not an HDF5 file"),
            ("project.yaml", b"bodyparts: [nose, nose]"),
            ("project.yaml", b"bodyparts: [nose]\nskeleton: [[nose, typo]]"),
            ("project.yaml", b"bodyparts: !!python/object:made.up.Type {}"),
            ("project.yaml", b"bodyparts: nose"),
            ("project.yaml", b"multianimalbodyparts: nose"),
            ("bad.yaml", b"unrecognized: file"),
            ("bad.json", b"{invalid}"),
            ("binary.zip", b""),
        ):
            with self.subTest(filename=filename, data=data), self.assertRaises(ValueError):
                parse_skeleton(filename, data)

    def test_size_limits_and_internal_slp_metadata(self):
        self.assertEqual(max_skeleton_bytes("config.yaml"), 2 * 1024**2)
        self.assertEqual(max_skeleton_bytes("project.slp"), 32 * 1024**2)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            parse_skeleton("large.json", bytes(max_skeleton_bytes("large.json") + 1))
        buffer = BytesIO()
        with h5py.File(buffer, "w") as handle:
            handle["metadata"] = h5py.ExternalLink("another-file.slp", "/metadata")
        with self.assertRaisesRegex(ValueError, "internal"):
            parse_skeleton("linked.slp", buffer.getvalue())

    def test_edges_can_be_empty_but_must_reference_distinct_known_points(self):
        self.assertEqual(validate_edges([], ["ear"]), [])
        self.assertEqual(validate_edges([("ear", "nose")], ["ear", "nose"]), [["ear", "nose"]])
        for invalid in ("ear", [None], [["ear"]], [["ear", "ear"]], [["ear", "tail"]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_edges(invalid, ["ear", "nose"])
