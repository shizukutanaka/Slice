"""Tests for slice.softbody — neural soft-tissue dynamics and export integration."""

import json
import math
import os
import tempfile
import unittest

from slice import anim3d, evaluate, mesh, pose, smpl, softbody
from slice.skeleton import PREDICTED
from tests.test_anim3d import _waving_sequence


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

    def test_serialization_roundtrip(self):
        model = softbody.NeuralConstitutiveModel()
        raw = model.to_dict()
        clone = softbody.NeuralConstitutiveModel.from_dict(json.loads(json.dumps(raw)))
        features = [0.2, 0.1, 0.4, 0.3, 0.5, 0.6]
        self.assertEqual(model.response(features), clone.response(features))

    def test_incomplete_external_model_is_rejected(self):
        with self.assertRaises(ValueError):
            softbody.NeuralConstitutiveModel.from_dict({"schema": "slice.neural-constitutive/1.0"})

    def test_training_reduces_loss(self):
        model = softbody.NeuralConstitutiveModel()
        samples = [
            ([0.0, 0.0, 0.0, 0.0, 0.5, 0.0], [0.7, 1.0, 0.8]),
            ([1.0, 1.0, 1.0, 1.0, 0.5, 1.0], [1.1, 1.1, 1.1]),
        ] * 4
        losses = model.train(samples, epochs=8, learning_rate=0.03, seed=3)
        self.assertEqual(len(losses), 8)
        self.assertLess(losses[-1], losses[0])


class TestSoftBodySimulation(unittest.TestCase):
    def test_static_simulation_is_finite_deterministic_and_honest(self):
        fit = _fit()
        a = softbody.simulate_mesh(fit, settle_seconds=0.08)
        b = softbody.simulate_mesh(fit, settle_seconds=0.08)
        self.assertEqual(a["state"], PREDICTED)
        self.assertEqual(a["schema"], "slice.softbody/1.0")
        self.assertGreater(a["solver"]["particle_count"], 500)
        self.assertGreater(a["solver"]["spring_count"], 800)
        self.assertGreater(a["diagnostics"]["max_displacement_m"], 0.0005)
        self.assertLess(a["diagnostics"]["max_displacement_m"], 0.16)
        self.assertEqual(len(a["vertices"]), len(a["rest_deltas"]))
        self.assertEqual(a["vertices"], b["vertices"])
        for vertex in a["vertices"][:100]:
            self.assertTrue(all(math.isfinite(c) for c in vertex))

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
                "name": "NeuralSoftBody",
                "deltas": result["rest_deltas"],
                "weight": 1.0,
            }],
            softbody_report=softbody.compact_report(result),
        )
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(len(prim["targets"]), 1)
        self.assertEqual(doc["meshes"][0]["weights"], [1.0])
        self.assertEqual(doc["meshes"][0]["extras"]["targetNames"], ["NeuralSoftBody"])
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


if __name__ == "__main__":
    unittest.main()
