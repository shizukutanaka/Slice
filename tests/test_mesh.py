"""Tests for slice.mesh — parametric skinned mesh, LBS, glTF 2.0 & OBJ export."""

import base64
import copy
import json
import math
import struct
import tempfile
import unittest

from slice import evaluate, mesh, pose, smpl, softbody
from slice.skeleton import PREDICTED


class TestSkinnedMesh(unittest.TestCase):
    def test_build_mesh_geometry_normals_and_lbs_weights(self):
        m = mesh.build_mesh()
        verts = m["vertices"]
        normals = m["normals"]
        faces = m["faces"]
        j0 = m["joints_0"]
        w0 = m["weights_0"]

        self.assertGreater(len(verts), 500)
        self.assertEqual(len(normals), len(verts))
        self.assertEqual(len(j0), len(verts))
        self.assertEqual(len(w0), len(verts))
        self.assertGreater(len(faces), 800)
        self.assertEqual(m["state"], PREDICTED)

        # Every face index is in range and non-degenerate
        n_v = len(verts)
        for i0, i1, i2 in faces:
            self.assertTrue(0 <= i0 < n_v and 0 <= i1 < n_v and 0 <= i2 < n_v)
            self.assertEqual(len({i0, i1, i2}), 3)

        # Every normal is unit length
        for nx, ny, nz in normals:
            self.assertAlmostEqual(math.sqrt(nx * nx + ny * ny + nz * nz), 1.0, places=4)

        # Every vertex has valid joint indices and weights summing to 1.0
        for js, ws in zip(j0, w0):
            for ji in js:
                self.assertTrue(0 <= ji < smpl.NUM_JOINTS)
            for wi in ws:
                self.assertGreaterEqual(wi, 0.0)
            self.assertAlmostEqual(sum(ws), 1.0, places=4)

    def test_build_mesh_weights_stay_convex_across_parameters(self):
        # The non-loader half of the weights_0 invariant, pinned:
        # load_mesh_template rejects negative weights and normalizes
        # rows to sum 1, and consumers (skin_mesh, soft-body extremity
        # sums, rest_space_deltas, glTF WEIGHTS_0) assume every mesh
        # they receive is a convex blend. build_mesh is the only
        # in-program source of mesh dicts, so its output must satisfy
        # the same invariant for every parameter combination — its
        # weights are parametric (clamped smoothstep capsule blends,
        # the ellipsoid's clamped base weight, unit pole weights) and
        # never actually depend on the betas / template values, which
        # this sweep demonstrates rather than assumes.
        cases = [
            ("default", (), {}),
            ("extreme_betas_pos", ([10.0, 10.0] + [0.0] * 8,), {}),
            ("extreme_betas_neg", ([-10.0, -10.0] + [0.0] * 8,), {}),
            ("mixed_betas", ([3.0, -3.0] + [1.0] * 8,), {}),
            ("coarse", (), {"radial_segments": 3, "rings": 1}),
            ("fine", (), {"radial_segments": 32, "rings": 8}),
        ]
        template = {
            "j_template": [
                (x * 3.0, y - 1.0, z) for (x, y, z) in smpl.J_TEMPLATE
            ],
            "j_shapedirs": smpl.J_SHAPEDIRS,
        }
        cases.append(
            ("custom_template", ([1.5, -2.0] + [0.0] * 8,), {"template": template})
        )
        for name, args, kwargs in cases:
            with self.subTest(case=name):
                m = mesh.build_mesh(*args, **kwargs)
                self.assertEqual(len(m["weights_0"]), len(m["vertices"]))
                for ws in m["weights_0"]:
                    for wi in ws:
                        self.assertGreaterEqual(wi, 0.0)
                        self.assertLessEqual(wi, 1.0)
                    self.assertAlmostEqual(sum(ws), 1.0, places=4)

    def test_skin_mesh_preserves_weights_and_joints_verbatim(self):
        # skin_mesh is the one transform that produces a new mesh dict
        # from an existing one; it must carry joints_0 / weights_0 over
        # untouched so a posed mesh keeps the source's invariant.
        m = mesh.build_mesh()
        thetas = [0.0] * 72
        thetas[17 * 3 + 2] = math.radians(60.0)
        fk = smpl.forward_kinematics([0.0] * 10, thetas, (0.0, 0.0, 0.0))
        posed = mesh.skin_mesh(m, fk)
        self.assertEqual(posed["weights_0"], m["weights_0"])
        self.assertEqual(posed["joints_0"], m["joints_0"])

    def test_lbs_identity_preserves_rest_vertices(self):
        m = mesh.build_mesh()
        fk = smpl.forward_kinematics([0.0] * 10, [0.0] * 72, (0.0, 0.0, 0.0))
        posed = mesh.skin_mesh(m, fk)
        for a, b in zip(m["vertices"], posed["vertices"]):
            for c0, c1 in zip(a, b):
                self.assertAlmostEqual(c0, c1, places=5)

    def test_lbs_deforms_limb_when_joint_rotates(self):
        m = mesh.build_mesh()
        thetas = [0.0] * 72
        thetas[17 * 3 + 2] = math.radians(60.0)  # raise right arm
        fk = smpl.forward_kinematics([0.0] * 10, thetas, (0.0, 0.0, 0.0))
        posed = mesh.skin_mesh(m, fk)

        # Vertices belonging to right arm should move upward (+Y)
        moved_up = 0
        for v_rest, v_pose, js, ws in zip(
            m["vertices"], posed["vertices"], m["joints_0"], m["weights_0"]
        ):
            if 19 in js or 21 in js:
                if v_pose[1] > v_rest[1] + 0.05:
                    moved_up += 1
        self.assertGreater(moved_up, 20)

    def test_skinned_gltf_structure_and_binary_buffers(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)
        fit_res, doc = mesh.from_skeleton(skel)

        self.assertEqual(doc["asset"]["version"], "2.0")
        self.assertEqual(doc["asset"]["extras"]["state"], PREDICTED)
        self.assertEqual(len(doc["nodes"]), 25)  # 24 SMPL joints + 1 mesh node
        self.assertEqual(len(doc["skins"]), 1)
        self.assertEqual(doc["skins"][0]["joints"], list(range(24)))
        self.assertEqual(doc["skins"][0]["skeleton"], 0)
        self.assertEqual(doc["scenes"][0]["nodes"], [0, 24])

        prim = doc["meshes"][0]["primitives"][0]
        for attr in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"):
            self.assertIn(attr, prim["attributes"])
        self.assertIn("indices", prim)

        # Decode base64 buffer and verify size, alignment, and IBMs
        uri = doc["buffers"][0]["uri"]
        prefix = "data:application/octet-stream;base64,"
        self.assertTrue(uri.startswith(prefix))
        raw = base64.b64decode(uri[len(prefix):])
        self.assertEqual(len(raw), doc["buffers"][0]["byteLength"])
        self.assertEqual(len(raw) % 4, 0)

        for bv in doc["bufferViews"]:
            self.assertEqual(bv["byteOffset"] % 4, 0)
            self.assertLessEqual(bv["byteOffset"] + bv["byteLength"], len(raw))

        # Check inverseBindMatrices accessor decodes 24 valid 4x4 matrices
        ibm_acc = doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]
        self.assertEqual(ibm_acc["type"], "MAT4")
        self.assertEqual(ibm_acc["count"], 24)
        ibm_bv = doc["bufferViews"][ibm_acc["bufferView"]]
        ibm_bytes = raw[ibm_bv["byteOffset"] : ibm_bv["byteOffset"] + ibm_bv["byteLength"]]
        self.assertEqual(len(ibm_bytes), 24 * 64)
        # First IBM (pelvis at origin) should have 1s on diagonal
        m0 = struct.unpack("<16f", ibm_bytes[:64])
        self.assertAlmostEqual(m0[0], 1.0, places=5)
        self.assertAlmostEqual(m0[5], 1.0, places=5)
        self.assertAlmostEqual(m0[10], 1.0, places=5)
        self.assertAlmostEqual(m0[15], 1.0, places=5)

        # Every joint node has unit quaternion rotation and honesty extras
        for i in range(24):
            q = doc["nodes"][i]["rotation"]
            self.assertAlmostEqual(sum(c * c for c in q), 1.0, places=4)
            self.assertEqual(doc["nodes"][i]["extras"]["state"], PREDICTED)

    def test_obj_export_valid_format(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)
        fit_res = smpl.fit(skel)
        obj_text = mesh.export_obj(fit_res)
        lines = obj_text.splitlines()
        v_lines = [l for l in lines if l.startswith("v ")]
        vn_lines = [l for l in lines if l.startswith("vn ")]
        f_lines = [l for l in lines if l.startswith("f ")]
        g_lines = [l for l in lines if l.startswith("g ")]
        self.assertGreater(len(v_lines), 500)
        self.assertEqual(len(vn_lines), len(v_lines))
        self.assertGreater(len(f_lines), 800)
        self.assertIn("g head", g_lines)
        self.assertIn("g chest", g_lines)

    def test_load_external_mesh_template(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({
                "name": "tiny_tri",
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 0, 0, 0]] * 3,
                "weights_0": [[2.0, 0.0, 0.0, 0.0]] * 3,
            }, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        self.assertEqual(len(m["vertices"]), 3)
        self.assertAlmostEqual(sum(m["weights_0"][0]), 1.0, places=5)

    def test_load_mesh_template_rejects_malformed_shapes(self):
        def valid_payload():
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 0, 0, 0]] * 3,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            }

        def mutated(name, key, value):
            payload = valid_payload()
            if value is _MISSING:
                del payload[key]
            else:
                payload[key] = value
            return (name, payload)

        _MISSING = object()
        cases = [
            ("root_not_object", []),
            mutated("missing_vertices", "vertices", _MISSING),
            mutated("vertices_not_list", "vertices", {}),
            mutated("scalar_vertex", "vertices", [0.0]),
            mutated("short_vertex", "vertices", [[0.0, 0.0]]),
            mutated("nonfinite_vertex", "vertices", [[float("nan"), 0.0, 0.0]]),
            mutated("bool_vertex", "vertices", [[True, 0.0, 0.0]]),
            mutated("scalar_face", "faces", [0]),
            mutated("short_face", "faces", [[0, 1]]),
            mutated("fractional_face", "faces", [[0, 1.5, 2]]),
            mutated("bool_face", "faces", [[0, 1, True]]),
            mutated("scalar_joint_row", "joints_0", [0]),
            mutated("short_joint_row", "joints_0", [[0, 0, 0]]),
            mutated("fractional_joint", "joints_0", [[0, 0, 0, 0.5]] * 3),
            mutated("scalar_weight_row", "weights_0", [0.0]),
            mutated("short_weight_row", "weights_0", [[1.0, 0.0, 0.0]]),
            mutated("nonfinite_weight", "weights_0", [[float("inf"), 0.0, 0.0, 0.0]] * 3),
        ]

        payload = valid_payload()
        payload["normals"] = 0.0
        cases.append(("normals_not_list", payload))
        payload = valid_payload()
        payload["normals"] = [[0.0, 0.0]]
        cases.append(("short_normal", payload))
        payload = valid_payload()
        payload["normals"] = [[0.0, 0.0, float("nan")]]
        cases.append(("nonfinite_normal", payload))

        for name, payload in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError):
                    mesh.load_mesh_template(path)

    def test_load_mesh_template_rejects_malformed_tail_fields(self):
        def valid_payload():
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 0, 0, 0]] * 3,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            }

        def mutated(key, value):
            payload = valid_payload()
            payload[key] = value
            return payload

        cases = [
            ("betas_string", mutated("betas", "bad"), "betas"),
            ("betas_non_list", mutated("betas", {"0": 1.0}), "betas"),
            ("betas_string_element", mutated("betas", ["bad"]), "betas"),
            ("betas_bool_element", mutated("betas", [True]), "betas"),
            ("betas_nan", mutated("betas", [float("nan")]), "betas"),
            ("betas_infinite", mutated("betas", [float("inf")]), "betas"),
            ("part_faces_non_dict", mutated("part_faces", [[0]]), "part_faces"),
            ("part_faces_value_string", mutated("part_faces", {"body": "0"}), "part_faces"),
            ("part_faces_index_out_of_range", mutated("part_faces", {"body": [1]}), "part_faces"),
            ("part_faces_negative_index", mutated("part_faces", {"body": [-1]}), "part_faces"),
            ("part_faces_fractional_index", mutated("part_faces", {"body": [0.5]}), "part_faces"),
            ("part_faces_bool_index", mutated("part_faces", {"body": [True]}), "part_faces"),
        ]
        payload = valid_payload()
        payload["normals"] = [[0.0, 0.0, 1.0]] * 2
        cases.append(("normals_length_mismatch", payload, "normals"))

        for name, payload, field in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError) as cm:
                    mesh.load_mesh_template(path)
                self.assertIn(field, str(cm.exception))

    def test_load_mesh_template_rejects_out_of_range_indices(self):
        def valid_payload():
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 0, 0, 0]] * 3,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            }

        def mutated(key, value):
            payload = valid_payload()
            payload[key] = value
            return payload

        cases = [
            ("faces_index_out_of_range", mutated("faces", [[0, 1, 999]]), "faces[0][2]"),
            ("faces_negative_index", mutated("faces", [[0, 1, -1]]), "faces[0][2]"),
            ("joints_0_index_out_of_range", mutated("joints_0", [[24, 0, 0, 0]] * 3), "joints_0[0][0]"),
            ("joints_0_negative_index", mutated("joints_0", [[-1, 0, 0, 0]] * 3), "joints_0[0][0]"),
        ]

        for name, payload, position in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError) as cm:
                    mesh.load_mesh_template(path)
                self.assertIn(position, str(cm.exception))

    def test_load_mesh_template_rejects_float32_overflow(self):
        # Finite doubles outside the float32 range load as numbers but can
        # never be packed into the glTF FLOAT accessors (struct.pack("<f")
        # raises OverflowError), so the loader rejects them up front.
        def valid_payload():
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 0, 0, 0]] * 3,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            }

        def mutated(key, value):
            payload = valid_payload()
            payload[key] = value
            return payload

        big = 1e308
        just_over = 3.4028234663852886e38 * (1 + 2 ** -24)
        cases = [
            ("vertex_beyond_float32", mutated("vertices", [[big, 0, 0], [1, 0, 0], [0, 1, 0]]), "vertices[0]"),
            ("vertex_negative_beyond_float32", mutated("vertices", [[-big, 0, 0], [1, 0, 0], [0, 1, 0]]), "vertices[0]"),
            ("vertex_just_over_float32_max", mutated("vertices", [[just_over, 0, 0], [1, 0, 0], [0, 1, 0]]), "vertices[0]"),
            ("normal_beyond_float32", mutated("normals", [[big, 0, 0]] * 3), "normals[0]"),
            ("weight_beyond_float32", mutated("weights_0", [[big, 0.0, 0.0, 0.0]] * 3), "weights_0[0]"),
            ("beta_beyond_float32", mutated("betas", [big]), "betas"),
            ("beta_negative_beyond_float32", mutated("betas", [-big]), "betas"),
        ]
        for name, payload, position in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError) as cm:
                    mesh.load_mesh_template(path)
                self.assertIn(position, str(cm.exception))
                self.assertIn("float32", str(cm.exception))

    def test_load_mesh_template_accepts_float32_max(self):
        flt_max = 3.4028234663852886e38
        payload = {
            "vertices": [[flt_max, 0, 0], [1, 0, 0], [0, -flt_max, 0]],
            "faces": [[0, 1, 2]],
            "joints_0": [[0, 0, 0, 0]] * 3,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            "betas": [flt_max, -flt_max],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        self.assertEqual(m["vertices"][0][0], flt_max)
        self.assertEqual(m["vertices"][2][1], -flt_max)
        self.assertEqual(m["betas"], [flt_max, -flt_max])

    def test_load_mesh_template_normalizes_stored_normals(self):
        # Stored normals are repaired to unit length at load, like
        # weights_0: mesh normals are unit vectors everywhere else in the
        # product (_compute_normals emits _vunit output) and the glTF / OBJ
        # exporters write them verbatim into formats whose consumers
        # assume unit length. A zero vector has no direction at all, so it
        # maps to the same (0, 1, 0) fallback _compute_normals uses.
        payload = {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]],
            "faces": [[0, 1, 2], [0, 1, 3]],
            "joints_0": [[0, 0, 0, 0]] * 6,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 6,
            "normals": [
                [0.0, 0.0, 0.0],          # zero -> fallback
                [2.0, 0.0, 0.0],          # non-unit -> rescaled
                [3.0, 0.0, 4.0],          # diagonal -> rescaled
                [1e-30, 0.0, 0.0],        # near-zero -> fallback
                [0.0, 0.0, 0.9999999],    # near-unit -> direction kept
                [0.0, 1.0, 0.0],          # already unit -> unchanged
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        expected = [
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.6, 0.0, 0.8),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
        ]
        self.assertEqual(len(m["normals"]), len(expected))
        for got, want in zip(m["normals"], expected):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, places=6)
            self.assertAlmostEqual(
                math.sqrt(sum(c * c for c in got)), 1.0, places=6)

    def test_load_mesh_template_rejects_repeated_index_faces(self):
        # A face with a repeated index is not a triangle. build_mesh only
        # ever emits three distinct indices per face, and the soft-body
        # solver's watertightness check counts undirected edge uses: a
        # repeated-index face adds two uses to one edge, flipping a closed
        # mesh to "open" and silently disabling volume preservation.
        # Dropping the face would renumber faces and break part_faces, so
        # the loader rejects it like an out-of-range index.
        def payload_with(face_rows):
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "faces": face_rows,
                "joints_0": [[0, 0, 0, 0]] * 4,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 4,
            }

        cases = [
            ("repeated_first", [[0, 0, 1]]),
            ("repeated_last", [[0, 1, 1]]),
            ("repeated_wrapped", [[1, 0, 1]]),
            ("point_face", [[2, 2, 2]]),
            ("valid_then_degenerate", [[0, 1, 2], [0, 0, 3]]),
        ]
        for name, face_rows in cases:
            with self.subTest(case=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload_with(face_rows), f)
                    path = f.name
                with self.assertRaises(ValueError) as ctx:
                    mesh.load_mesh_template(path)
                self.assertIn("distinct", str(ctx.exception))

    def test_load_mesh_template_accepts_duplicate_vertices_and_zero_area_faces(self):
        # The accepted side of the line, pinned: duplicate vertex
        # coordinates are standard in real mesh data (seams), and merging
        # them would break the joints_0 / weights_0 correspondence.
        # Zero-area faces with three distinct indices (collinear points,
        # or two corners on duplicate coordinates) arise from float32
        # rounding of real data; they contribute nothing to normals or
        # volume and rasterize to nothing, so they load unchanged.
        payload = {
            "vertices": [
                [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 0],  # duplicate coordinates of vertex 0
                [2, 0, 0],  # collinear with vertices 0 and 1
            ],
            "faces": [
                [0, 1, 2], [0, 2, 3],  # the valid quad
                [4, 1, 2],              # face on the duplicate vertex
                [0, 1, 5],              # collinear -> zero area
                [0, 4, 1],              # duplicate coords -> zero area
            ],
            "joints_0": [[0, 0, 0, 0]] * 6,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 6,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        # Nothing merged, dropped, or renumbered.
        self.assertEqual(len(m["vertices"]), 6)
        self.assertEqual(len(m["faces"]), 5)
        self.assertEqual(m["vertices"][4], m["vertices"][0])
        self.assertEqual(m["faces"][4], (0, 4, 1))
        for n in m["normals"]:
            for c in n:
                self.assertTrue(math.isfinite(c))

    def test_loaded_template_exports_unit_normals_to_gltf(self):
        # Regression pin for the export boundary: before the load-time
        # repair, a stored zero / non-unit normal flowed verbatim into
        # the glTF NORMAL accessor.
        payload = {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "faces": [[0, 1, 2]],
            "joints_0": [[0, 0, 0, 0]] * 3,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            "normals": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}
        doc = mesh.to_skinned_gltf(fit, mesh=m)
        buf = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])
        acc = doc["accessors"][1]  # NORMAL
        view = doc["bufferViews"][acc["bufferView"]]
        vals = struct.unpack_from(
            "<%df" % (acc["count"] * 3), buf, view.get("byteOffset", 0))
        for i in range(acc["count"]):
            n = vals[3 * i:3 * i + 3]
            self.assertAlmostEqual(
                math.sqrt(sum(c * c for c in n)), 1.0, places=6)

    def test_load_mesh_template_normalizes_betas_and_part_faces(self):
        payload = {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0],
                         [1, 1, 0], [2, 0, 0], [2, 1, 0]],
            "faces": [[0, 1, 2], [3, 4, 5]],
            "joints_0": [[0, 0, 0, 0]] * 6,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 6,
            "betas": [1, -0.25, 2.5],
            "part_faces": {"body": [0], "integral_float": [1.0], "empty": []},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)

        self.assertEqual(m["betas"], [1.0, -0.25, 2.5])
        self.assertTrue(all(type(b) is float for b in m["betas"]))
        self.assertEqual(m["part_faces"], {"body": [0], "integral_float": [1], "empty": []})
        self.assertTrue(all(
            type(index) is int
            for indices in m["part_faces"].values()
            for index in indices
        ))

    def test_load_mesh_template_rejects_non_partition_part_faces(self):
        # part_faces must partition the faces: the OBJ exporter emits
        # exactly the listed faces grouped by part, so an unassigned face
        # would silently vanish from the OBJ (the glTF exporter writes
        # every face regardless) and a doubly assigned face would be
        # emitted as duplicated geometry.
        def payload(part_faces):
            return {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [1, 1, 0], [2, 0, 0], [2, 1, 0]],
                "faces": [[0, 1, 2], [3, 4, 5]],
                "joints_0": [[0, 0, 0, 0]] * 6,
                "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 6,
                "part_faces": part_faces,
            }

        cases = [
            ("duplicate_within_part", {"body": [0, 0, 1]}),
            ("duplicate_across_parts", {"body": [0], "extra": [0, 1]}),
            ("unassigned_face", {"body": [0]}),
            ("empty_mapping", {}),
        ]
        for name, part_faces in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload(part_faces), f)
                    path = f.name
                with self.assertRaises(ValueError) as cm:
                    mesh.load_mesh_template(path)
                self.assertIn("part_faces", str(cm.exception))

    def test_load_mesh_template_partition_part_faces_exports_every_face_once(self):
        payload = {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0],
                         [1, 1, 0], [2, 0, 0], [2, 1, 0]],
            "faces": [[0, 1, 2], [3, 4, 5]],
            "joints_0": [[0, 0, 0, 0]] * 6,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 6,
            "part_faces": {"body": [0], "extra": [1], "empty": []},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        m = mesh.load_mesh_template(path)
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72, "transl": (0.0, 0.0, 0.0)}
        obj_text = mesh.export_obj(fit, mesh=m, posed=False)
        f_lines = [l for l in obj_text.splitlines() if l.startswith("f ")]
        self.assertEqual(len(f_lines), len(m["faces"]))

    def test_load_mesh_template_accepts_duplicate_joint_slots(self):
        # The accepted side of the line for joints_0, pinned: a joint
        # index may repeat within one vertex row — in zero-weight
        # padding slots (build_mesh's own convention is (a, b, 0, 0),
        # and a fully padded row is (0, 0, 0, 0)) and even across
        # nonzero-weight slots. Unlike a repeated-index face or a
        # non-partition part_faces, a duplicate joint corrupts no
        # consumer: load normalizes weights_0 to sum 1, and every
        # consumer of the pair — skin_mesh, the soft-body extremity
        # weights, rest_space_deltas, and the glTF skinning equation
        # downstream — sums the per-slot contributions linearly, so a
        # duplicated joint contributes exactly its merged weight.
        # Measured: the duplicated encodings below skin bit-identically
        # to their merged forms under a posed FK. The loader therefore
        # keeps the rows verbatim (no silent merging or renumbering,
        # which would rewrite data the template author may round-trip).
        def load(joints_row, weights_row):
            payload = {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [joints_row, [0, 0, 0, 0], [0, 0, 0, 0]],
                "weights_0": [weights_row, [1.0, 0.0, 0.0, 0.0],
                              [1.0, 0.0, 0.0, 0.0]],
            }
            with tempfile.NamedTemporaryFile("w", suffix=".json",
                                             delete=False) as f:
                json.dump(payload, f)
                path = f.name
            return mesh.load_mesh_template(path)

        thetas = [0.0] * 72
        thetas[3 * 3 + 0] = 0.7    # joint 3 about X
        thetas[5 * 3 + 1] = -0.5   # joint 5 about Y
        thetas[7 * 3 + 2] = 0.9    # joint 7 about Z
        fk = smpl.forward_kinematics([0.0] * 10, thetas, (0.0, 0.0, 0.0))

        cases = [
            ("duplicate_across_weighted_slots",
             ([5, 5, 3, 0], [0.30, 0.40, 0.30, 0.0]),
             ([5, 3, 0, 0], [0.70, 0.30, 0.0, 0.0])),
            ("duplicate_with_one_zero_weight",
             ([5, 5, 3, 0], [0.60, 0.0, 0.40, 0.0]),
             ([5, 3, 0, 0], [0.60, 0.40, 0.0, 0.0])),
            ("all_four_slots_same_joint",
             ([7, 7, 7, 7], [0.25, 0.25, 0.25, 0.25]),
             ([7, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])),
            ("duplicate_unnormalized_weights",
             ([5, 5, 3, 0], [3.0, 4.0, 3.0, 0.0]),
             ([5, 3, 0, 0], [7.0, 3.0, 0.0, 0.0])),
        ]
        for name, (ja, wa), (jb, wb) in cases:
            with self.subTest(name=name):
                ma = load(ja, wa)
                mb = load(jb, wb)
                # Rows are kept verbatim — not merged, not renumbered.
                self.assertEqual(ma["joints_0"][0], tuple(ja))
                pa = mesh.skin_mesh(ma, fk)["vertices"][0]
                pb = mesh.skin_mesh(mb, fk)["vertices"][0]
                self.assertEqual(pa, pb)
                da = softbody.rest_space_deltas(ma, fk, [(0.01, -0.02, 0.03)])[0]
                db = softbody.rest_space_deltas(mb, fk, [(0.01, -0.02, 0.03)])[0]
                self.assertEqual(da, db)

    def test_load_mesh_template_rejects_negative_weights(self):
        # The rejected side of the line for weights_0, pinned: any
        # negative component makes the template malformed, whatever the
        # row's sum. Before this guard, a row with sum > 0 passed
        # through (and a small-sum row was even amplified by the
        # normalization: (0.5, -0.25) loaded as (2, -1)), while a row
        # with sum <= 0 was silently replaced wholesale by (1, 0, 0, 0)
        # — discarding a meaningful positive component along with the
        # negative one. build_mesh never emits a negative weight, the
        # glTF WEIGHTS_0 model is a convex blend (its normalized
        # encodings cannot represent a negative value), and no consumer
        # interprets one: skin_mesh extrapolates without bound,
        # rest_space_deltas inverts an ill-conditioned blend, and the
        # soft-body extremity sum is skewed before its clamp. Unlike a
        # duplicate joints_0 slot, a negative weight reduces to no
        # non-negative equivalent, and clamping it would silently change
        # the deformation — so the loader rejects, as it does for a
        # repeated-index face or a non-partition part_faces.
        def load(weights_row):
            payload = {
                "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "faces": [[0, 1, 2]],
                "joints_0": [[0, 1, 0, 0]] * 3,
                "weights_0": [weights_row, [1.0, 0.0, 0.0, 0.0],
                              [1.0, 0.0, 0.0, 0.0]],
            }
            with tempfile.NamedTemporaryFile("w", suffix=".json",
                                             delete=False) as f:
                json.dump(payload, f)
                path = f.name
            return mesh.load_mesh_template(path)

        cases = [
            ("negative_with_unit_sum", [2.0, -1.0, 0.0, 0.0]),
            ("negative_small_sum", [0.5, -0.25, 0.0, 0.0]),
            ("negative_huge_extrapolation", [1001.0, -1000.0, 0.0, 0.0]),
            ("negative_with_negative_sum", [-2.0, 1.0, 0.0, 0.0]),
            ("all_negative", [-1.0, -1.0, 0.0, 0.0]),
            ("tiny_negative", [1.0, -1e-9, 0.0, 0.0]),
        ]
        for name, row in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    load(row)
                self.assertIn("weights_0[0]", str(ctx.exception))

        # The surviving conventions, pinned: an all-zero row is an
        # unpainted vertex and still falls back to a full bind on its
        # first joint slot, and an unnormalized non-negative row is
        # still rescaled — so every loaded row is a convex blend.
        m = load([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(m["weights_0"][0], (1.0, 0.0, 0.0, 0.0))
        m = load([2.0, 1.0, 1.0, 0.0])
        self.assertEqual(m["weights_0"][0], (0.5, 0.25, 0.25, 0.0))
        for ws in m["weights_0"]:
            for wi in ws:
                self.assertGreaterEqual(wi, 0.0)
                self.assertLessEqual(wi, 1.0)
            self.assertAlmostEqual(sum(ws), 1.0, places=7)

    def test_validate_mesh_dict_accepts_produced_meshes(self):
        # The accepted side of the pass-through contract, pinned: every
        # mesh the product itself produces — build_mesh across its
        # parameter space, a load_mesh_template result, and a skin_mesh
        # result (weights carried verbatim, normals recomputed) —
        # passes validate_mesh_dict, and the check does not mutate the
        # dict it inspects.
        candidates = [mesh.build_mesh()]
        candidates.append(mesh.build_mesh(
            [10.0] * 10, radial_segments=4, rings=1))
        candidates.append(mesh.build_mesh(
            [-10.0] * 10, radial_segments=24, rings=6))
        fk = smpl.forward_kinematics(
            [0.0] * smpl.NUM_BETAS, [0.0] * (smpl.NUM_JOINTS * 3),
            (0.0, 0.0, 0.0))
        candidates.append(mesh.skin_mesh(candidates[0], fk))
        payload = {
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "faces": [[0, 1, 2]],
            "joints_0": [[0, 0, 0, 0]] * 3,
            "weights_0": [[1.0, 0.0, 0.0, 0.0]] * 3,
            "normals": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        candidates.append(mesh.load_mesh_template(path))
        for candidate in candidates:
            before = copy.deepcopy(candidate)
            self.assertIsNone(mesh.validate_mesh_dict(candidate))
            self.assertEqual(candidate, before)

    def test_passthrough_mesh_rejected_at_entry_points(self):
        # The rejected side, pinned: a caller-supplied mesh= dict
        # bypasses both producers of valid meshes, and before this
        # guard each malformed class below flowed into a consumer that
        # corrupted silently — out-of-range / negative joints and
        # negative or unnormalized weights packed verbatim into glTF
        # (or, in skin_mesh, wrapping to the last joint and rescaling
        # the blend), a joints_0 length mismatch desynchronizing the
        # glTF accessor counts, a non-partition part_faces dropping or
        # duplicating OBJ faces, a repeated-index face flipping the
        # soft-body solver's watertightness test, non-unit normals
        # written verbatim. The entry points now reject each class
        # with ValueError, mirroring the loader's rejections.
        def small(**over):
            m = {
                "vertices": [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                             (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
                "normals": [(0.0, 0.0, 1.0)] * 4,
                "faces": [(0, 1, 2), (1, 3, 2)],
                "joints_0": [(0, 0, 0, 0)] * 4,
                "weights_0": [(1.0, 0.0, 0.0, 0.0)] * 4,
                "part_faces": {"body": [0, 1]},
                "betas": [0.0] * 10,
                "state": PREDICTED,
                "basis": "test",
            }
            m.update(over)
            return m

        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}
        cases = [
            ("negative_joint", small(joints_0=[(-1, 0, 0, 0)] * 4), "joints_0"),
            ("joint_at_num_joints", small(joints_0=[(24, 0, 0, 0)] * 4), "joints_0"),
            ("negative_weight", small(weights_0=[(1.5, -0.5, 0.0, 0.0)] * 4), "weights_0"),
            ("unnormalized_weights", small(weights_0=[(2.0, 0.0, 0.0, 0.0)] * 4), "weights_0"),
            ("all_zero_weights", small(weights_0=[(0.0, 0.0, 0.0, 0.0)] * 4), "weights_0"),
            ("short_joints", small(joints_0=[(0, 0, 0, 0)] * 2), "vertices length"),
            ("repeated_face", small(faces=[(0, 1, 1), (1, 3, 2)]), "faces[0]"),
            ("face_index_out_of_range", small(faces=[(0, 1, 9), (1, 3, 2)]), "faces[0]"),
            ("non_unit_normal", small(normals=[(2.0, 0.0, 0.0)] * 4), "normals[0]"),
            ("zero_normal", small(normals=[(0.0, 0.0, 0.0)] * 4), "normals[0]"),
            ("nan_vertex", small(vertices=[(float("nan"), 0.0, 0.0),
                                           (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                           (1.0, 1.0, 0.0)]), "vertices[0]"),
            ("part_faces_gap", small(part_faces={"body": [0]}), "part_faces"),
            ("part_faces_duplicate", small(part_faces={"body": [0, 1, 1]}), "part_faces"),
            ("missing_weights", {k: v for k, v in small().items()
                                 if k != "weights_0"}, "weights_0"),
        ]
        for name, m, marker in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    mesh.validate_mesh_dict(m)
                self.assertIn(marker, str(ctx.exception))
                with self.assertRaises(ValueError):
                    mesh.to_skinned_gltf(fit, mesh=m)
                with self.assertRaises(ValueError):
                    mesh.export_obj(fit, mesh=m, posed=False)

        # A valid hand-built dict still exports through both entry
        # points (the guard rejects malformed input, not foreign input).
        doc = mesh.to_skinned_gltf(fit, mesh=small())
        self.assertEqual(doc["accessors"][0]["count"], 4)
        obj_text = mesh.export_obj(fit, mesh=small(), posed=False)
        f_lines = [l for l in obj_text.splitlines() if l.startswith("f ")]
        self.assertEqual(len(f_lines), 2)

    def test_passthrough_template_rejected_at_entry_points(self):
        # The template= half of the pass-through contract: a template
        # dict bypasses smpl.load_template, and the consumers failed
        # silently on a malformed one — a NaN joint position
        # propagated into the mesh vertices and into the glTF JSON as
        # a bare NaN token, a beyond-float32 value only exploded as
        # an OverflowError when the exporter packed it, and a missing
        # j_shapedirs was a bare KeyError here but silently defaulted
        # in the FK helper. The entry points now reject the classes
        # load_template rejects, with ValueError.
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}
        points = [list(p) for p in smpl.J_TEMPLATE]

        def tpl(**over):
            t = {"j_template": points, "j_shapedirs": smpl.J_SHAPEDIRS}
            t.update(over)
            return t

        cases = [
            ("nan_j_template",
             tpl(j_template=[[float("nan"), 0.0, 0.0]] + points[1:])),
            ("beyond_float32",
             tpl(j_template=[[1e300, 0.0, 0.0]] + points[1:])),
            ("short_j_template", tpl(j_template=points[:-1])),
            ("missing_shapedirs", {"j_template": points}),
        ]
        for name, t in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    mesh.build_mesh(template=t)
                with self.assertRaises(ValueError):
                    mesh.to_skinned_gltf(fit, template=t)
                with self.assertRaises(ValueError):
                    mesh.export_obj(fit, template=t)

        # A valid hand-built template still flows through all three.
        good = tpl(name="hand_built")
        m = mesh.build_mesh(template=good)
        self.assertEqual(len(m["vertices"]), len(mesh.build_mesh()["vertices"]))
        doc = mesh.to_skinned_gltf(fit, template=good)
        self.assertIn("meshes", doc)
        self.assertTrue(mesh.export_obj(fit, template=good).startswith("# Slice"))

    def test_fit_entries_reject_malformed_fit(self):
        # The fit-dict half of the pass-through contract: a fit dict
        # handed straight to to_skinned_gltf / export_obj bypasses
        # smpl.fit, and the exporters read its keys raw — a NaN
        # coefficient propagated through forward kinematics into the
        # packed vertices (and into the OBJ text as `nan`), a missing
        # key escaped as a bare KeyError, a short transl as a bare
        # IndexError, and a string betas was silently reinterpreted
        # digit by digit. Both entries now check the dict with
        # smpl.validate_fit_dict first, so they reject what fit would
        # never emit, with ValueError.
        base = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
                "transl": (0.0, 0.0, 0.0)}

        def var(**kw):
            f = dict(base)
            f.update(kw)
            return f

        cases = [
            ("nan_betas", var(betas=[float("nan")] + [0.0] * 9)),
            ("nan_thetas", var(thetas=[float("nan")] + [0.0] * 71)),
            ("inf_thetas", var(thetas=[float("inf")] + [0.0] * 71)),
            ("beyond_float32", var(thetas=[1e300] + [0.0] * 71)),
            ("missing_betas",
             {k: v for k, v in base.items() if k != "betas"}),
            ("missing_thetas",
             {k: v for k, v in base.items() if k != "thetas"}),
            ("missing_transl",
             {k: v for k, v in base.items() if k != "transl"}),
            ("short_thetas", var(thetas=[0.0] * 71)),
            ("short_transl", var(transl=[0.0, 0.0])),
            ("long_betas", var(betas=[0.0] * 11)),
            ("bool_betas", var(betas=[True] + [0.0] * 9)),
            ("string_betas", var(betas="1234567890")),
            ("non_dict", [1, 2, 3]),
        ]
        for name, f in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    mesh.to_skinned_gltf(f)
                with self.assertRaises(ValueError):
                    mesh.export_obj(f)
                with self.assertRaises(ValueError):
                    mesh.export_obj(f, posed=False)

        # A valid fit still flows through all three.
        doc = mesh.to_skinned_gltf(base)
        self.assertIn("meshes", doc)
        self.assertTrue(mesh.export_obj(base).startswith("# Slice"))
        self.assertTrue(
            mesh.export_obj(base, posed=False).startswith("# Slice"))

    def test_export_obj_rejects_malformed_softbody_result(self):
        # export_obj writes a softbody result's vertices into the OBJ
        # verbatim; before this guard a non-finite component landed in
        # the text as `nan`/`inf`, a string row was silently
        # reinterpreted digit by digit ("123" became the vertex
        # (1, 2, 3) via per-character float()), and a missing
        # schema/state header key was a bare KeyError.
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}
        verts = [(0.0, 0.0, 0.0)] * len(mesh.build_mesh()["vertices"])

        def result(**over):
            r = {"schema": "slice.softbody/1.0", "state": PREDICTED,
                 "vertices": verts}
            r.update(over)
            return r

        cases = [
            ("nan_vertex",
             result(vertices=[(float("nan"), 0.0, 0.0)] + verts[1:]), "vertices[0]"),
            ("inf_vertex",
             result(vertices=[(float("inf"), 0.0, 0.0)] + verts[1:]), "vertices[0]"),
            ("string_vertex", result(vertices=["123"] + verts[1:]), "vertices[0]"),
            ("short_vertex", result(vertices=[(0.0, 0.0)] + verts[1:]), "vertices[0]"),
            ("long_vertex",
             result(vertices=[(0.0, 0.0, 0.0, 0.0)] + verts[1:]), "vertices[0]"),
            ("missing_schema",
             {k: v for k, v in result().items() if k != "schema"}, "schema"),
            ("missing_state",
             {k: v for k, v in result().items() if k != "state"}, "state"),
            ("missing_vertices",
             {k: v for k, v in result().items() if k != "vertices"}, "vertices"),
            ("not_a_dict", [1, 2, 3], "dict"),
        ]
        for name, r, marker in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    mesh.export_obj(fit, softbody_result=r)
                self.assertIn(marker, str(ctx.exception))

        # A well-formed hand-built result exports, with its provenance
        # in the header line.
        text = mesh.export_obj(fit, softbody_result=result())
        self.assertIn("# softbody: slice.softbody/1.0 predicted", text)

    def test_build_mesh_never_duplicates_a_joint_across_weighted_slots(self):
        # The build side of the contract: build_mesh emits at most two
        # influencing joints per vertex, in slots 0-1, with the
        # remaining slots zero-weight padding on joint 0 — so a joint
        # is never duplicated across nonzero-weight slots in generated
        # output, even though the loader accepts such rows (see the
        # acceptance pin above).
        m = mesh.build_mesh()
        for js, ws in zip(m["joints_0"], m["weights_0"]):
            weighted = [j for j, w in zip(js, ws) if w != 0.0]
            self.assertEqual(len(weighted), len(set(weighted)))
            self.assertEqual(list(ws[2:]), [0.0, 0.0])

    def test_build_mesh_part_faces_is_a_partition(self):
        m = mesh.build_mesh()
        assigned = [
            index
            for indices in m["part_faces"].values()
            for index in indices
        ]
        self.assertEqual(sorted(assigned), list(range(len(m["faces"]))))
        for part, indices in m["part_faces"].items():
            self.assertTrue(indices, f"part {part} must not be empty")


if __name__ == "__main__":
    unittest.main()
