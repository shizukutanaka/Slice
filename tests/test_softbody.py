"""Tests for slice.softbody — neural soft-tissue dynamics and export integration."""

import base64
import json
import math
import os
import struct
import tempfile
import unittest

from slice import anim3d, evaluate, mesh, pose, smpl, softbody
from slice.skeleton import PREDICTED
from tests.test_anim3d import _waving_sequence


def _gltf_accessor_floats(doc, accessor_index):
    acc = doc["accessors"][accessor_index]
    uri = doc["buffers"][0]["uri"]
    blob = base64.b64decode(uri.split(",", 1)[1])
    view = doc["bufferViews"][acc["bufferView"]]
    offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    count = int(acc["count"]) * ncomp
    return list(struct.unpack_from(f"<{count}f", blob, offset))


def _fit(iterations=5):
    bmp, _ = evaluate.draw_case()
    skel = pose.HeuristicPoseEstimator().estimate(bmp)
    return smpl.fit(skel, iterations=iterations)


class TestNeuralConstitutiveModel(unittest.TestCase):
    def test_response_is_deterministic_and_bounded(self):
        model = softbody.NeuralConstitutiveModel()
        features = [0.3, 0.4, 0.2, 0.1, 0.7, 0.8]
        a = model.response(features)
        b = model.response(features)
        self.assertEqual(a, b)
        self.assertGreaterEqual(a["stiffness_scale"], 0.55)
        self.assertLessEqual(a["stiffness_scale"], 1.25)
        self.assertGreaterEqual(a["damping_scale"], 0.60)
        self.assertLessEqual(a["damping_scale"], 1.20)
        self.assertGreaterEqual(a["inertia_scale"], 0.55)
        self.assertLessEqual(a["inertia_scale"], 1.25)

    def test_response_scales_matches_reference_mlp_path(self):
        model = softbody.NeuralConstitutiveModel()
        for features in (
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.4, 0.2, 0.1, 0.7, 0.8],
            [2.5, 1.7, 0.9, 2.2, 0.2, 1.0],
        ):
            raw = model.raw_outputs(features)
            expected = (
                0.90 + 0.35 * math.tanh(raw[0]),
                0.90 + 0.30 * math.tanh(raw[1]),
                0.90 + 0.35 * math.tanh(raw[2]),
            )
            got = model.response_scales(features)
            for a, b in zip(expected, got):
                self.assertAlmostEqual(a, b, places=12)

    def test_serialization_roundtrip(self):
        model = softbody.NeuralConstitutiveModel()
        raw = model.to_dict()
        clone = softbody.NeuralConstitutiveModel.from_dict(json.loads(json.dumps(raw)))
        features = [0.2, 0.1, 0.4, 0.3, 0.5, 0.6]
        self.assertEqual(model.response(features), clone.response(features))

    def test_incomplete_external_model_is_rejected(self):
        with self.assertRaises(ValueError):
            softbody.NeuralConstitutiveModel.from_dict({"schema": "slice.neural-constitutive/1.0"})

    def test_non_finite_biases_are_rejected(self):
        # Weights already reject non-finite values via _finite_rows; biases
        # must too — a NaN bias otherwise propagates through tanh and turns
        # every response scale (and the whole simulation) NaN.
        for key in ("hidden_biases", "output_biases"):
            for bad in (float("nan"), float("inf"), float("-inf")):
                raw = softbody.DEFAULT_MODEL.to_dict()
                raw[key][0] = bad
                with self.subTest(key=key, bad=bad):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        softbody.NeuralConstitutiveModel.from_dict(raw)
        with self.assertRaisesRegex(ValueError, "finite"):
            softbody.NeuralConstitutiveModel(hidden_biases=[float("nan")] * 8)
        with self.assertRaisesRegex(ValueError, "finite"):
            softbody.NeuralConstitutiveModel(output_biases=[0.0, float("inf"), 0.0])

    def test_load_rejects_nan_token_in_biases(self):
        raw = softbody.DEFAULT_MODEL.to_dict()
        raw["hidden_biases"][0] = float("nan")
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f:
            f.write(json.dumps(raw))  # bare NaN token; json.load accepts it
            path = f.name
        try:
            with self.assertRaisesRegex(ValueError, "finite"):
                softbody.NeuralConstitutiveModel.load(path)
        finally:
            os.unlink(path)

    def test_large_finite_biases_still_accepted(self):
        # Finite values keep the pre-existing behaviour (no float32 range
        # gate for this model): tanh saturates and responses stay bounded.
        raw = softbody.DEFAULT_MODEL.to_dict()
        raw["hidden_biases"][0] = 1e308
        raw["output_biases"][0] = -1e308
        model = softbody.NeuralConstitutiveModel.from_dict(raw)
        resp = model.response([0.3, 0.4, 0.2, 0.1, 0.7, 0.8])
        for value in resp.values():
            self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(resp["stiffness_scale"], 0.55)
        self.assertLessEqual(resp["stiffness_scale"], 1.25)

    def test_training_reduces_loss(self):
        model = softbody.NeuralConstitutiveModel()
        samples = [
            ([0.0, 0.0, 0.0, 0.0, 0.5, 0.0], [0.7, 1.0, 0.8]),
            ([1.0, 1.0, 1.0, 1.0, 0.5, 1.0], [1.1, 1.1, 1.1]),
        ] * 4
        losses = model.train(samples, epochs=8, learning_rate=0.03, seed=3)
        self.assertEqual(len(losses), 8)
        self.assertLess(losses[-1], losses[0])
        self.assertIn("supervised training in Slice", model.provenance)
        self.assertEqual(model.to_dict()["provenance"], model.provenance)

    def test_training_sample_parsing_loss_and_split_validation(self):
        doc = {
            "schema": "slice.neural-constitutive-samples/1.0",
            "provenance": "unit-test measured fixture",
            "samples": [
                {"input": [0.0, 0.0, 0.0, 0.0, 0.5, 0.0], "target": [0.7, 1.0, 0.8]},
                {"input": [1.0, 1.0, 1.0, 1.0, 0.5, 1.0], "target": [1.1, 1.1, 1.1]},
                [[0.2, 0.1, 0.2, 0.1, 0.5, 0.2], [0.9, 0.9, 0.9]],
                [[0.8, 0.9, 0.8, 0.9, 0.5, 0.8], [1.0, 1.0, 1.0]],
            ],
        }
        samples, provenance = softbody.parse_training_samples(doc)
        self.assertEqual(provenance, "unit-test measured fixture")
        self.assertEqual(len(samples), 4)
        self.assertGreater(softbody.training_loss(softbody.DEFAULT_MODEL, samples), 0.0)
        train, val = softbody.split_training_samples(samples, 0.25, seed=3)
        self.assertEqual((len(train), len(val)), (3, 1))
        train2, val2 = softbody.split_training_samples(samples, 0.25, seed=3)
        self.assertEqual((train, val), (train2, val2))

        bad = dict(doc)
        bad["samples"] = [{"input": [0.0] * 6, "target": [1.4, 1.0, 1.0]}]
        with self.assertRaisesRegex(ValueError, "outside reachable range"):
            softbody.parse_training_samples(bad)
        bad = dict(doc)
        bad["samples"] = [{"input": [float("nan")] * 6, "target": [1.0, 1.0, 1.0]}]
        with self.assertRaisesRegex(ValueError, "finite"):
            softbody.parse_training_samples(bad)
        with self.assertRaisesRegex(ValueError, "unsupported neural training sample schema"):
            softbody.parse_training_samples({"schema": "other", "samples": doc["samples"]})
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            softbody.NeuralConstitutiveModel().train(samples, epochs=1, learning_rate=float("nan"))

    def test_custom_model_provenance_and_fingerprint_in_result(self):
        raw = softbody.DEFAULT_MODEL.to_dict()
        raw["output_biases"][0] += 0.12
        raw["provenance"] = "unit-test calibration fixture"
        model = softbody.NeuralConstitutiveModel.from_dict(raw)
        clone = softbody.NeuralConstitutiveModel.from_dict(
            json.loads(json.dumps(model.to_dict()))
        )
        self.assertEqual(clone.provenance, "unit-test calibration fixture")
        exact_copy = softbody.NeuralConstitutiveModel.from_dict(softbody.DEFAULT_MODEL.to_dict())
        self.assertEqual(
            softbody.neural_model_report(exact_copy)["provenance"],
            "external weights identical to deterministic built-in constitutive prior",
        )

        fit = _fit(iterations=3)
        result = softbody.simulate_mesh(
            fit, neural_model=model, settle_seconds=0.03,
        )
        report = result["neural_model"]
        default_report = softbody.neural_model_report(softbody.DEFAULT_MODEL)
        self.assertEqual(report["provenance"], "unit-test calibration fixture")
        self.assertNotEqual(report["fingerprint_sha256"], default_report["fingerprint_sha256"])
        self.assertRegex(report["fingerprint_sha256"], r"^[0-9a-f]{64}$")
        default_result = softbody.simulate_mesh(fit, settle_seconds=0.03)
        max_delta = max(
            abs(a - b)
            for va, vb in zip(default_result["vertices"], result["vertices"])
            for a, b in zip(va, vb)
        )
        self.assertGreater(max_delta, 1e-7)


class TestSoftBodySimulation(unittest.TestCase):
    def test_simulate_mesh_rejects_malformed_mesh_data(self):
        # A caller-supplied mesh_data= bypasses both producers of
        # valid meshes, and the solver does not defend itself: a
        # repeated-index face flips its edge-use watertightness test
        # and silently disables volume preservation, and a negative
        # joint index wraps to the last joint in skinning. The
        # simulate entry points now validate mesh_data with
        # mesh.validate_mesh_dict before any solving happens.
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}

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

        cases = [
            ("repeated_face", small(faces=[(0, 1, 1), (1, 3, 2)]), "faces[0]"),
            ("negative_joint", small(joints_0=[(-1, 0, 0, 0)] * 4), "joints_0"),
            ("negative_weight", small(weights_0=[(1.5, -0.5, 0.0, 0.0)] * 4), "weights_0"),
        ]
        for name, m, marker in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    softbody.simulate_mesh(fit, mesh_data=m, settle_seconds=0.01)
                self.assertIn(marker, str(ctx.exception))
                with self.assertRaises(ValueError):
                    softbody.simulate_clip(
                        {"betas": [0.0] * 10, "fps": 24.0,
                         "frames": [{"thetas": [0.0] * 72,
                                     "transl": (0.0, 0.0, 0.0)}]},
                        mesh_data=m,
                    )

    def test_simulate_rejects_malformed_template(self):
        # The template= sibling of the mesh_data guard above: a
        # caller-supplied template bypasses smpl.load_template, and a
        # NaN joint position would propagate through the FK anchors
        # into the simulated vertices without any error. The simulate
        # entry points validate it via _mesh_and_fk before solving.
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
               "transl": (0.0, 0.0, 0.0)}
        bad = {
            "j_template": [[float("nan"), 0.0, 0.0]]
                          + [list(p) for p in smpl.J_TEMPLATE][1:],
            "j_shapedirs": smpl.J_SHAPEDIRS,
        }
        with self.assertRaises(ValueError) as ctx:
            softbody.simulate_mesh(fit, template=bad, settle_seconds=0.01)
        self.assertIn("j_template[0]", str(ctx.exception))
        with self.assertRaises(ValueError):
            softbody.simulate_clip(
                {"betas": [0.0] * 10, "fps": 24.0,
                 "frames": [{"thetas": [0.0] * 72,
                             "transl": (0.0, 0.0, 0.0),
                             "frame": 0, "time_s": 0.0}]},
                template=bad,
            )
        # A valid hand-built template is accepted by both.
        good = {"j_template": [list(p) for p in smpl.J_TEMPLATE],
                "j_shapedirs": smpl.J_SHAPEDIRS}
        res = softbody.simulate_mesh(fit, template=good, settle_seconds=0.01)
        self.assertEqual(res["state"], PREDICTED)

    def test_simulate_mesh_rejects_malformed_fit(self):
        # The fit-dict sibling of the mesh_data / template guards
        # above: a fit dict handed straight to simulate_mesh bypasses
        # smpl.fit, and _mesh_and_fk read its keys raw — a NaN
        # coefficient propagated through the FK anchors into the
        # simulated vertices, and a missing key escaped as a bare
        # KeyError. The funnel now checks the dict with
        # smpl.validate_fit_dict before solving.
        base = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
                "transl": (0.0, 0.0, 0.0)}

        def var(**kw):
            f = dict(base)
            f.update(kw)
            return f

        cases = [
            ("nan_betas", var(betas=[float("nan")] + [0.0] * 9)),
            ("nan_thetas", var(thetas=[float("nan")] + [0.0] * 71)),
            ("missing_betas",
             {k: v for k, v in base.items() if k != "betas"}),
            ("missing_transl",
             {k: v for k, v in base.items() if k != "transl"}),
            ("short_thetas", var(thetas=[0.0] * 71)),
            ("short_transl", var(transl=[0.0, 0.0])),
            ("long_betas", var(betas=[0.0] * 11)),
            ("string_betas", var(betas="1234567890")),
            ("non_dict", [1, 2, 3]),
        ]
        for name, f in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    softbody.simulate_mesh(f, settle_seconds=0.01)

        # A valid fit still simulates.
        res = softbody.simulate_mesh(base, settle_seconds=0.01)
        self.assertEqual(res["state"], PREDICTED)

    def test_compact_report_rejects_incomplete_result(self):
        # compact_report copies six provenance keys verbatim into
        # exports; a dict missing one failed with a bare KeyError.
        # It now names the missing key in a ValueError.
        fit = _fit()
        result = softbody.simulate_mesh(fit, settle_seconds=0.02)
        for key in ("schema", "state", "basis", "solver",
                    "neural_model", "diagnostics"):
            with self.subTest(key=key):
                broken = {k: v for k, v in result.items() if k != key}
                with self.assertRaises(ValueError) as ctx:
                    softbody.compact_report(broken)
                self.assertIn(key, str(ctx.exception))
        with self.assertRaises(ValueError):
            softbody.compact_report([1, 2, 3])

    def test_animated_gltf_rejects_malformed_softbody_frames(self):
        # to_animated_gltf validates the frame structure of a
        # caller-supplied softbody_result up front: a frame without
        # its index previously survived until the uncompressed
        # fallback path (softbody_basis=0) died on it with a bare
        # KeyError, and a result missing a provenance key died the
        # same way inside compact_report.
        seq = _waving_sequence(3)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=4)
        result = softbody.simulate_clip(clip, substeps_per_frame=1)

        broken = dict(result)
        broken["frames"] = [dict(fr) for fr in result["frames"]]
        del broken["frames"][0]["frame"]
        with self.assertRaises(ValueError) as ctx:
            anim3d.to_animated_gltf(clip, softbody_result=broken, softbody_basis=0)
        self.assertIn("frame", str(ctx.exception))

        broken = dict(result)
        del broken["diagnostics"]
        with self.assertRaises(ValueError) as ctx:
            anim3d.to_animated_gltf(clip, softbody_result=broken)
        self.assertIn("diagnostics", str(ctx.exception))

        with self.assertRaises(ValueError):
            anim3d.to_animated_gltf(clip, softbody_result=[1, 2, 3])

    def test_static_simulation_is_finite_deterministic_and_honest(self):
        fit = _fit()
        a = softbody.simulate_mesh(fit, settle_seconds=0.08)
        b = softbody.simulate_mesh(fit, settle_seconds=0.08)
        self.assertEqual(a["state"], PREDICTED)
        self.assertEqual(a["schema"], "slice.softbody/1.0")
        self.assertGreater(a["solver"]["particle_count"], 500)
        self.assertGreater(a["solver"]["spring_count"], 800)
        self.assertEqual(a["solver"]["volume_preservation"], 1.0)
        self.assertGreater(a["solver"]["target_volume_m3"], 0.0)
        self.assertLess(abs(a["solver"]["final_volume_error_percent"]), 0.01)
        self.assertGreater(a["diagnostics"]["max_displacement_m"], 0.0005)
        self.assertLess(a["diagnostics"]["max_displacement_m"], 0.16)
        self.assertEqual(len(a["vertices"]), len(a["rest_deltas"]))
        self.assertEqual(a["vertices"], b["vertices"])
        for vertex in a["vertices"][:100]:
            self.assertTrue(all(math.isfinite(c) for c in vertex))

    def test_anchor_rest_lengths_and_validation(self):
        fit = _fit(iterations=3)
        rest_mesh = mesh.build_mesh(fit["betas"])
        fk = smpl.forward_kinematics(fit["betas"], fit["thetas"], fit["transl"])
        anchors = mesh.skin_mesh(rest_mesh, fk)["vertices"]
        solver = softbody.NeuralSurrogateSoftBodySolver(rest_mesh)
        lengths = solver.anchor_rest_lengths(anchors)
        self.assertEqual(len(lengths), len(solver.edges))
        self.assertTrue(all(v > 0.0 for v in lengths))
        solver.reset(anchors)
        with self.assertRaises(ValueError):
            solver.step(1.0 / 240.0, anchors, rest_lengths=lengths[:-1])
        with self.assertRaisesRegex(ValueError, "volume_preservation"):
            softbody.NeuralSurrogateSoftBodySolver(rest_mesh, volume_preservation=1.1)

    def test_solver_constructor_rejects_invalid_scalar_knobs(self):
        rest_mesh = mesh.build_mesh([0.0] * 10)
        scalar_names = (
            "particle_mass_kg",
            "anchor_stiffness",
            "spring_stiffness",
            "damping",
            "ground_y",
            "max_offset_m",
            "volume_preservation",
        )
        for name in scalar_names:
            for bad in (float("nan"), float("inf"), float("-inf"), 10**10000, True, "1.0"):
                with self.subTest(name=name, bad=bad):
                    with self.assertRaises(ValueError) as ctx:
                        softbody.NeuralSurrogateSoftBodySolver(rest_mesh, **{name: bad})
                    self.assertIn(name, str(ctx.exception))

        ranged_cases = (
            ("particle_mass_kg", 0.0),
            ("particle_mass_kg", -0.1),
            ("anchor_stiffness", -0.1),
            ("spring_stiffness", -0.1),
            ("damping", -0.1),
            ("max_offset_m", 0.0),
            ("max_offset_m", -0.1),
            ("volume_preservation", -0.1),
            ("volume_preservation", 1.1),
        )
        for name, bad in ranged_cases:
            with self.subTest(name=name, bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    softbody.NeuralSurrogateSoftBodySolver(rest_mesh, **{name: bad})
                self.assertIn(name, str(ctx.exception))

    def test_solver_constructor_accepts_default_and_boundary_scalars(self):
        rest_mesh = mesh.build_mesh([0.0] * 10)
        solver = softbody.NeuralSurrogateSoftBodySolver(rest_mesh)
        self.assertEqual(solver.particle_mass, 0.045)
        self.assertEqual(solver.anchor_stiffness, 42.0)
        self.assertEqual(solver.spring_stiffness, 32.0)
        self.assertEqual(solver.damping, 8.5)
        self.assertIsNone(solver.ground_y)
        self.assertEqual(solver.max_offset, 0.16)
        self.assertEqual(solver.volume_preservation, 1.0)

        for volume_preservation in (0.0, 1.0):
            with self.subTest(volume_preservation=volume_preservation):
                boundary = softbody.NeuralSurrogateSoftBodySolver(
                    rest_mesh,
                    particle_mass_kg=1e-12,
                    anchor_stiffness=0.0,
                    spring_stiffness=0.0,
                    damping=0.0,
                    ground_y=-0.4,
                    max_offset_m=1e-4,
                    volume_preservation=volume_preservation,
                )
                self.assertEqual(boundary.particle_mass, 1e-5)
                self.assertEqual(boundary.max_offset, 0.01)
                self.assertEqual(boundary.volume_preservation, volume_preservation)

    def test_open_mesh_disables_volume_constraint_honestly(self):
        rest_mesh = mesh.build_mesh([0.0] * 10)
        open_mesh = dict(rest_mesh)
        open_mesh["faces"] = rest_mesh["faces"][1:]
        solver = softbody.NeuralSurrogateSoftBodySolver(open_mesh)
        positions = [list(v) for v in rest_mesh["vertices"]]
        solver.reset(positions)
        self.assertIsNone(solver.target_volume)
        self.assertEqual(solver.volume_constraint_report(), "unavailable_open_mesh")

        inconsistent = dict(rest_mesh)
        inconsistent["faces"] = [list(f) for f in rest_mesh["faces"]]
        inconsistent["faces"][0][1], inconsistent["faces"][0][2] = (
            inconsistent["faces"][0][2], inconsistent["faces"][0][1],
        )
        inconsistent_solver = softbody.NeuralSurrogateSoftBodySolver(inconsistent)
        inconsistent_solver.reset(positions)
        self.assertEqual(
            inconsistent_solver.volume_constraint_report(), "unavailable_inconsistent_winding",
        )

    def test_mesh_volume_gradient_matches_finite_difference(self):
        rest_mesh = mesh.build_mesh([0.0] * 10)
        vertices = [list(v) for v in rest_mesh["vertices"]]
        volume, gradients = softbody._mesh_volume_and_gradients(
            vertices, rest_mesh["faces"],
        )
        self.assertAlmostEqual(
            volume, softbody.mesh_volume(vertices, rest_mesh["faces"]), places=12,
        )
        eps = 1e-6
        for vertex_index in (0, 100, 500, 1000):
            for component in range(3):
                plus = [row[:] for row in vertices]
                minus = [row[:] for row in vertices]
                plus[vertex_index][component] += eps
                minus[vertex_index][component] -= eps
                numerical = (
                    softbody.mesh_volume(plus, rest_mesh["faces"])
                    - softbody.mesh_volume(minus, rest_mesh["faces"])
                ) / (2.0 * eps)
                self.assertAlmostEqual(
                    gradients[vertex_index][component], numerical, places=10,
                )

    def test_volume_preservation_limits_dynamic_volume_collapse(self):
        seq = _waving_sequence(6)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=4)
        free = softbody.simulate_clip(
            clip, substeps_per_frame=1, volume_preservation=0.0,
        )
        preserved = softbody.simulate_clip(
            clip, substeps_per_frame=1, volume_preservation=1.0,
        )
        free_error = max(
            abs(fr["diagnostics"]["volume_error_percent"]) for fr in free["frames"]
        )
        preserved_error = max(
            abs(fr["diagnostics"]["volume_error_percent"]) for fr in preserved["frames"]
        )
        self.assertGreater(free_error, 0.5)
        self.assertLess(preserved_error, 0.05)
        self.assertLess(preserved_error, free_error * 0.1)
        self.assertEqual(preserved["solver"]["volume_preservation"], 1.0)
        self.assertEqual(preserved["solver"]["volume_constraint"], "closed_surface_projection")
        self.assertEqual(free["solver"]["volume_constraint"], "disabled")
        self.assertGreater(preserved["solver"]["target_volume_m3"], 0.0)
        self.assertEqual(
            preserved["solver"]["max_abs_volume_error_percent"],
            round(preserved_error, 5),
        )
        self.assertTrue(
            all(math.isfinite(c) for fr in preserved["frames"] for v in fr["vertices"] for c in v)
        )

    def test_rest_space_delta_inverse_skinning_is_close(self):
        fit = _fit()
        result = softbody.simulate_mesh(fit, settle_seconds=0.05)
        rest_mesh = mesh.build_mesh(fit["betas"])
        fk = smpl.forward_kinematics(fit["betas"], fit["thetas"], fit["transl"])
        # For single-weighted vertices the inverse rotation should reconstruct
        # the posed-world displacement nearly exactly.
        checked = 0
        for delta, rest_delta, joints, weights in zip(
            result["displacements"], result["rest_deltas"],
            rest_mesh["joints_0"], rest_mesh["weights_0"],
        ):
            if weights[0] < 0.999 or checked >= 30:
                continue
            R = fk["world_rotations"][joints[0]]
            out = softbody._mat3_vec(R, rest_delta)
            for c in range(3):
                self.assertAlmostEqual(out[c], delta[c], places=5)
            checked += 1
        self.assertGreater(checked, 5)

    def test_clip_simulation_carries_continuous_state(self):
        seq = _waving_sequence(4)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=4)
        result = softbody.simulate_clip(clip, substeps_per_frame=2)
        self.assertEqual(result["state"], PREDICTED)
        self.assertEqual(len(result["frames"]), 4)
        self.assertGreater(result["diagnostics"]["max_displacement_m"], 0.0005)
        for fr in result["frames"]:
            self.assertEqual(len(fr["vertices"]), len(fr["rest_deltas"]))
            self.assertTrue(all(math.isfinite(c) for v in fr["vertices"] for c in v))

    def test_static_gltf_contains_weighted_softbody_morph_target(self):
        fit = _fit()
        result = softbody.simulate_mesh(fit, settle_seconds=0.05)
        doc = mesh.to_skinned_gltf(
            fit,
            extra_morph_targets=[{
                "name": "NeuralSurrogateSoftBody",
                "deltas": result["rest_deltas"],
                "weight": 1.0,
            }],
            softbody_report=softbody.compact_report(result),
        )
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(len(prim["targets"]), 1)
        self.assertEqual(doc["meshes"][0]["weights"], [1.0])
        self.assertEqual(doc["meshes"][0]["extras"]["targetNames"], ["NeuralSurrogateSoftBody"])
        self.assertEqual(doc["asset"]["extras"]["softbody"]["state"], PREDICTED)

    def test_animated_gltf_contains_softbody_weight_animation(self):
        seq = _waving_sequence(3)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=4)
        result = softbody.simulate_clip(clip, substeps_per_frame=1)
        doc = anim3d.to_animated_gltf(clip, softbody_result=result)
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(len(prim["targets"]), 3)
        weight_channels = [
            ch for ch in doc["animations"][0]["channels"]
            if ch["target"]["path"] == "weights"
        ]
        self.assertEqual(len(weight_channels), 1)
        sampler = doc["animations"][0]["samplers"][weight_channels[0]["sampler"]]
        acc = doc["accessors"][sampler["output"]]
        self.assertEqual(acc["count"], 9)
        self.assertEqual(doc["animations"][0]["extras"]["softbody"]["state"], PREDICTED)

    def test_frame_delta_compression_is_low_rank_and_honest(self):
        frames = []
        for fi in range(14):
            a = math.sin(fi * 0.31)
            b = math.cos(fi * 0.23)
            frames.append([
                (0.01 * a, 0.004 * b, 0.0),
                (0.006 * a + 0.002 * b, 0.0, 0.003 * b),
                (0.0, 0.005 * a, 0.002 * a - 0.001 * b),
                (0.002 * b, 0.003 * a, 0.0),
            ])
        comp = softbody.compress_frame_deltas(frames, max_basis=5, relative_error=0.0)
        self.assertIsNotNone(comp)
        report = comp["report"]
        self.assertLessEqual(report["basis_count"], 5)
        self.assertGreater(report["scalar_compression_ratio"], 2.0)
        self.assertLess(report["max_absolute_error_m"], 1e-10)
        self.assertEqual(len(comp["coefficients"]), 14)
        self.assertEqual(len(comp["coefficients"][0]), report["basis_count"])
        comp2 = softbody.compress_frame_deltas(frames, max_basis=5, relative_error=0.0)
        self.assertEqual(comp["coefficients"], comp2["coefficients"])
        flat_basis = [
            [c for row in basis for c in row]
            for basis in comp["basis_deltas"]
        ]
        for bi, u in enumerate(flat_basis):
            self.assertAlmostEqual(sum(x * x for x in u), 1.0, places=7)
            for v in flat_basis[bi + 1:]:
                self.assertAlmostEqual(sum(x * y for x, y in zip(u, v)), 0.0, places=7)
        self.assertIsNone(softbody.compress_frame_deltas(frames, max_basis=0))
        self.assertIsNone(softbody.compress_frame_deltas(frames[:5], max_basis=5, relative_error=0.0))
        self.assertIsNone(softbody.compress_frame_deltas(frames[:14], max_basis=1, relative_error=0.0))
        with self.assertRaises(ValueError):
            softbody.compress_frame_deltas([frames[0], frames[0][:-1]], max_basis=1)

    def test_long_animated_gltf_compresses_softbody_morphs(self):
        seq = _waving_sequence(14)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=4)
        result = softbody.simulate_clip(clip, substeps_per_frame=1)
        exact = anim3d.to_animated_gltf(clip, softbody_result=result, softbody_basis=0)
        doc = anim3d.to_animated_gltf(clip, softbody_result=result, softbody_basis=12)
        exact_prim = exact["meshes"][0]["primitives"][0]
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(len(exact_prim["targets"]), 14)
        self.assertLess(len(prim["targets"]), 14)
        names = doc["meshes"][0]["extras"]["targetNames"]
        self.assertTrue(all(n.startswith("SoftBodyBasis") for n in names))

        weight_channels = [
            ch for ch in doc["animations"][0]["channels"]
            if ch["target"]["path"] == "weights"
        ]
        sampler = doc["animations"][0]["samplers"][weight_channels[0]["sampler"]]
        acc = doc["accessors"][sampler["output"]]
        self.assertEqual(acc["count"], 14 * len(prim["targets"]))
        self.assertLess(len(doc["buffers"][0]["uri"]), len(exact["buffers"][0]["uri"]))

        expected = softbody.compress_frame_deltas(
            [fr["rest_deltas"] for fr in result["frames"]], max_basis=12,
        )
        weights = _gltf_accessor_floats(doc, sampler["output"])
        width = len(prim["targets"])
        for fi, row in enumerate(expected["coefficients"]):
            got = weights[fi * width:(fi + 1) * width]
            for a, b in zip(row, got):
                self.assertAlmostEqual(a, b, places=6)
        first_target = _gltf_accessor_floats(doc, prim["targets"][0]["POSITION"])
        first_basis = [c for xyz in expected["basis_deltas"][0] for c in xyz]
        for a, b in zip(first_basis[:30], first_target[:30]):
            self.assertAlmostEqual(a, b, places=6)

        report = doc["animations"][0]["extras"]["softbody"]["morph_compression"]
        self.assertEqual(report["schema"], "slice.softbody.morph-compression/1.0")
        self.assertEqual(report["frame_count"], 14)
        self.assertEqual(report["relative_error_target"], 0.005)
        self.assertGreater(report["scalar_compression_ratio"], 1.0)
        self.assertLess(report["mean_absolute_error_m"], 0.001)
        self.assertLess(report["max_absolute_error_m"], 0.01)


class TestSoftBodyCLI(unittest.TestCase):
    def test_softbody_cli_writes_json(self):
        from slice import __main__ as cli, bitmap
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            bmp, _ = evaluate.draw_case()
            img = os.path.join(td, "fig.png")
            out = os.path.join(td, "softbody.json")
            with open(img, "wb") as f:
                f.write(bitmap.encode_png(bmp))
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main(["softbody", img, "--settle", "0.05", "-o", out])
            self.assertEqual(rc, 0)
            with open(out, encoding="utf-8") as f:
                doc = json.load(f)
            self.assertEqual(doc["schema"], "slice.softbody/1.0")
            self.assertEqual(doc["state"], PREDICTED)
            self.assertGreater(doc["diagnostics"]["max_displacement_m"], 0.0)

    def test_softbody_train_cli_writes_calibrated_model_and_report(self):
        from slice import __main__ as cli
        import contextlib
        import io

        samples = []
        for i in range(8):
            if i % 2:
                x = [1.0, 1.0, 1.0, 1.0, 0.5, 1.0]
                y = [1.1, 1.1, 1.1]
            else:
                x = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]
                y = [0.7, 1.0, 0.8]
            samples.append({"input": x, "target": y})
        doc = {
            "schema": "slice.neural-constitutive-samples/1.0",
            "provenance": "unit-test training measurements",
            "samples": samples,
        }
        with tempfile.TemporaryDirectory() as td:
            sample_path = os.path.join(td, "samples.json")
            model_path = os.path.join(td, "calibrated.json")
            with open(sample_path, "w", encoding="utf-8") as f:
                json.dump(doc, f)
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main([
                    "softbody-train", sample_path, "-o", model_path,
                    "--epochs", "8", "--learning-rate", "0.03",
                    "--seed", "3", "--validation-fraction", "0.25",
                ])
            self.assertEqual(rc, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["schema"], "slice.neural-constitutive-training/1.0")
            self.assertEqual((report["train_count"], report["validation_count"]), (6, 2))
            self.assertLess(report["final_train_loss"], report["initial_train_loss"])
            self.assertRegex(report["fingerprint_sha256"], r"^[0-9a-f]{64}$")
            with open(model_path, encoding="utf-8") as f:
                model_doc = json.load(f)
            self.assertEqual(model_doc["schema"], "slice.neural-constitutive/1.0")
            self.assertIn("unit-test training measurements", model_doc["provenance"])
            self.assertEqual(model_doc["training"]["validation_count"], 2)
            self.assertLess(
                model_doc["training"]["final_train_loss"],
                model_doc["training"]["initial_train_loss"],
            )
            model = softbody.NeuralConstitutiveModel.from_dict(model_doc)
            self.assertEqual(
                softbody.neural_model_report(model)["fingerprint_sha256"],
                report["fingerprint_sha256"],
            )

            continued_path = os.path.join(td, "continued.json")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main([
                    "softbody-train", sample_path, "-o", continued_path,
                    "--base-model", model_path, "--epochs", "1",
                    "--validation-fraction", "0",
                ])
            self.assertEqual(rc, 0, stderr.getvalue())
            continued_report = json.loads(stdout.getvalue())
            self.assertEqual(
                continued_report["base_fingerprint_sha256"],
                report["fingerprint_sha256"],
            )
            self.assertEqual(continued_report["validation_count"], 0)
            self.assertIsNone(continued_report["final_validation_loss"])

            bad_path = os.path.join(td, "bad.json")
            bad = dict(doc)
            bad["samples"] = [{"input": [0.0] * 6, "target": [1.4, 1.0, 1.0]}]
            with open(bad_path, "w", encoding="utf-8") as f:
                json.dump(bad, f)
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main(["softbody-train", bad_path, "-o", model_path])
            self.assertEqual(rc, 2)
            self.assertIn("outside reachable range", stderr.getvalue())

    def test_mesh_and_anim3d_cli_accept_custom_neural_model(self):
        from slice import __main__ as cli, bitmap
        import contextlib
        import io

        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "CLI calibration fixture"
        with tempfile.TemporaryDirectory() as td:
            bmp, _ = evaluate.draw_case()
            img = os.path.join(td, "fig.png")
            model_path = os.path.join(td, "neural.json")
            with open(img, "wb") as f:
                f.write(bitmap.encode_png(bmp))
            with open(model_path, "w", encoding="utf-8") as f:
                json.dump(raw_model, f)

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main([
                    "mesh", img, "--format", "gltf", "--softbody",
                    "--softbody-settle", "0.03", "--neural-model", model_path,
                ])
            self.assertEqual(rc, 0, stderr.getvalue())
            mesh_doc = json.loads(stdout.getvalue())
            self.assertEqual(
                mesh_doc["asset"]["extras"]["softbody"]["neural_model"]["provenance"],
                "CLI calibration fixture",
            )

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main([
                    "anim3d", img, img, "--format", "gltf", "--softbody",
                    "--softbody-substeps", "1", "--neural-model", model_path,
                ])
            self.assertEqual(rc, 0, stderr.getvalue())
            anim_doc = json.loads(stdout.getvalue())
            self.assertEqual(
                anim_doc["animations"][0]["extras"]["softbody"]["neural_model"]["provenance"],
                "CLI calibration fixture",
            )

            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = cli.main([
                    "mesh", img, "--format", "gltf", "--neural-model", model_path,
                ])
            self.assertEqual(rc, 2)
            self.assertIn("--neural-model requires --softbody", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
