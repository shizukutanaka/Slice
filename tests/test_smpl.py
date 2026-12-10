"""Tests for slice.smpl — SMPL-24 FK, θ/β fitting, and docs/SMPL.md alignment."""

import json
import math
import tempfile
import unittest

from slice import depth, evaluate, pose, smpl
from slice.skeleton import OBSERVED, PREDICTED, Joint, Skeleton


class TestSMPLMathAndSchema(unittest.TestCase):
    def test_rodrigues_roundtrip_and_orthogonality(self):
        for aa in (
            (0.0, 0.0, 0.0),
            (0.5, -0.3, 0.2),
            (0.0, math.pi / 2.0, 0.0),
            (0.0, 0.0, math.pi),
            (-1.2, 0.8, -0.4),
        ):
            R = smpl.rodrigues(aa)
            # R^T R == I
            RtR = smpl._mat3_mul(smpl._mat3_T(R), R)
            for r in range(3):
                for c in range(3):
                    expected = 1.0 if r == c else 0.0
                    self.assertAlmostEqual(RtR[r][c], expected, places=5)
            aa2 = smpl.rotmat_to_axis_angle(R)
            R2 = smpl.rodrigues(aa2)
            for r in range(3):
                for c in range(3):
                    self.assertAlmostEqual(R[r][c], R2[r][c], places=4)

    def test_quaternion_unit_length(self):
        R = smpl.rodrigues((0.7, -0.5, 1.1))
        q = smpl.rotmat_to_quat(R)
        self.assertAlmostEqual(sum(x * x for x in q), 1.0, places=6)

    def test_align_vectors_maps_source_to_target(self):
        for v1, v2 in (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((0.0, -1.0, 0.0), (0.3, -0.8, 0.5)),
            ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),  # 180-deg anti-parallel
            ((0.0, 1.0, 0.0), (0.0, 1.0, 0.0)),   # identity
        ):
            R = smpl.align_vectors(v1, v2)
            u1 = smpl._vunit(v1)
            u2 = smpl._vunit(v2)
            mapped = smpl._mat3_vec(R, u1)
            for a, b in zip(mapped, u2):
                self.assertAlmostEqual(a, b, places=5)

    def test_smpl_vocabulary_matches_spec(self):
        self.assertEqual(len(smpl.SMPL_JOINTS), 24)
        self.assertEqual(len(smpl.SMPL_PARENTS), 24)
        self.assertEqual(len(smpl.J_TEMPLATE), 24)
        self.assertEqual(len(smpl.J_SHAPEDIRS), 10)
        # Key correspondences from docs/SMPL.md
        self.assertEqual(smpl.SLICE_TO_SMPL["pelvis"], 0)
        self.assertEqual(smpl.SLICE_TO_SMPL["spine"], 3)
        self.assertEqual(smpl.SLICE_TO_SMPL["chest"], 9)
        self.assertEqual(smpl.SLICE_TO_SMPL["neck"], 12)
        self.assertEqual(smpl.SLICE_TO_SMPL["head"], 15)
        self.assertEqual(smpl.SLICE_TO_SMPL["shoulder_l"], 16)
        self.assertEqual(smpl.SLICE_TO_SMPL["wrist_r"], 21)

    def test_zero_fk_equals_template(self):
        fk = smpl.forward_kinematics([0.0] * 10, [0.0] * 72, (0.1, -0.2, 0.3))
        for i in range(24):
            for k, t in enumerate((0.1, -0.2, 0.3)):
                self.assertAlmostEqual(
                    fk["joints"][i][k], smpl.J_TEMPLATE[i][k] + t, places=6
                )


class TestSMPLFitting(unittest.TestCase):
    def test_fit_recovers_pose_from_synthetic_figure(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)
        res = smpl.fit(skel)

        self.assertEqual(res["state"], PREDICTED)
        self.assertEqual(len(res["betas"]), 10)
        self.assertEqual(len(res["global_orient"]), 3)
        self.assertEqual(len(res["body_pose"]), 69)
        self.assertEqual(len(res["thetas"]), 72)
        self.assertEqual(len(res["transl"]), 3)
        self.assertEqual(len(res["joints_3d"]), 24)
        self.assertIsNotNone(res["fit_error_m"])
        self.assertLess(res["fit_error_m"], 0.15)

        # Unmapped SMPL joints stay honestly tagged as interpolated/prior
        self.assertEqual(res["joints_3d"]["spine2"]["source_state"], "interpolated")
        self.assertEqual(res["joints_3d"]["left_collar"]["source_state"], "interpolated")
        self.assertEqual(res["joints_3d"]["left_hand"]["source_state"], "prior")
        for j in res["joints_3d"].values():
            self.assertEqual(j["state"], PREDICTED)

    def test_fit_recovers_known_betas_and_arm_rotation(self):
        # Generate a ground-truth SMPL pose with taller beta0 and raised right arm
        gt_betas = [1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        gt_thetas = [0.0] * 72
        # Rotate right_shoulder (17) upward around +Z by 45 degrees
        gt_thetas[17 * 3 + 2] = math.radians(45.0)
        fk_gt = smpl.forward_kinematics(gt_betas, gt_thetas)

        # Build a DepthResult directly from ground truth
        joints_m = {}
        skel = Skeleton(400, 400)
        for s_name, idx in smpl.SLICE_TO_SMPL.items():
            x, y, z = fk_gt["joints"][idx]
            joints_m[s_name] = {
                "x": x, "y": y, "z": z,
                "xy_state": OBSERVED, "z_state": PREDICTED,
                "confidence": 0.95,
            }
            skel.set(Joint(s_name, 200.0 + x * 150.0, 200.0 - y * 150.0, 0.95, state=OBSERVED))

        d_res = {"estimator": "gt_synthetic", "px_per_m": 150.0, "joints_m": joints_m}
        fit_res = smpl.fit(skel, depth_result=d_res, iterations=15)

        # Beta0 should move strongly positive (taller than template)
        self.assertGreater(fit_res["betas"][0], 0.8)
        # Fitted 3D error should be very small (< 3 cm)
        self.assertLess(fit_res["fit_error_m"], 0.03)
        # Right elbow/wrist should end up raised (y > shoulder y)
        j3 = fit_res["joints_3d"]
        self.assertGreater(j3["right_wrist"]["y"], j3["right_shoulder"]["y"] + 0.15)

    def test_empty_skeleton_returns_neutral(self):
        res = smpl.fit(Skeleton(100, 100))
        self.assertEqual(res["betas"], [0.0] * 10)
        self.assertEqual(res["thetas"], [0.0] * 72)
        self.assertIsNone(res["fit_error_m"])

    def test_load_external_template(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({
                "name": "custom_test_smpl",
                "j_template": [list(p) for p in smpl.J_TEMPLATE],
            }, f)
            path = f.name
        tpl = smpl.load_template(path)
        self.assertEqual(tpl["name"], "custom_test_smpl")
        self.assertEqual(len(tpl["j_template"]), 24)

    def test_load_template_rejects_malformed_shapes(self):
        valid_points = [list(p) for p in smpl.J_TEMPLATE]
        valid_basis = [[0.0, 0.0, 0.0] for _ in range(24)]
        cases = [
            ("root_not_object", []),
            ("short_template", {"j_template": valid_points[:-1]}),
            ("scalar_point", {"j_template": [0.0] + valid_points[1:]}),
            ("short_point", {"j_template": [[0.0, 0.0]] + valid_points[1:]}),
            ("nonfinite_point", {"j_template": [[float("nan"), 0.0, 0.0]] + valid_points[1:]}),
            ("bool_point", {"j_template": [[True, 0.0, 0.0]] + valid_points[1:]}),
            ("scalar_shapedirs_basis", {"j_template": valid_points, "j_shapedirs": [0.0]}),
            (
                "short_shapedirs_basis",
                {"j_template": valid_points, "j_shapedirs": [valid_basis[:-1]]},
            ),
            (
                "scalar_shapedirs_point",
                {"j_template": valid_points, "j_shapedirs": [[0.0] + valid_basis[1:]]},
            ),
            (
                "short_shapedirs_point",
                {"j_template": valid_points, "j_shapedirs": [[[0.0, 0.0]] + valid_basis[1:]]},
            ),
            (
                "nonfinite_shapedirs_point",
                {
                    "j_template": valid_points,
                    "j_shapedirs": [[[float("inf"), 0.0, 0.0]] + valid_basis[1:]],
                },
            ),
        ]
        for name, payload in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError):
                    smpl.load_template(path)

    def test_load_template_rejects_float32_overflow(self):
        # Finite doubles outside the float32 range load as numbers but
        # flow into forward kinematics / mesh building, whose outputs are
        # packed as glTF FLOAT accessors: j_template values raise
        # OverflowError at export, and j_shapedirs values can overflow
        # to inf in J(beta) and leak Infinity tokens into the glTF JSON.
        # The loader rejects them up front, like load_mesh_template.
        valid_points = [list(p) for p in smpl.J_TEMPLATE]
        valid_basis = [[0.0, 0.0, 0.0] for _ in range(24)]
        big = 1e308
        just_over = 3.4028234663852886e38 * (1 + 2 ** -24)
        cases = [
            (
                "template_beyond_float32",
                {"j_template": [[big, 0.0, 0.0]] + valid_points[1:]},
                "j_template[0]",
            ),
            (
                "template_negative_beyond_float32",
                {"j_template": [[-big, 0.0, 0.0]] + valid_points[1:]},
                "j_template[0]",
            ),
            (
                "template_just_over_float32_max",
                {"j_template": [[just_over, 0.0, 0.0]] + valid_points[1:]},
                "j_template[0]",
            ),
            (
                "shapedirs_beyond_float32",
                {
                    "j_template": valid_points,
                    "j_shapedirs": [[[big, 0.0, 0.0]] + valid_basis[1:]],
                },
                "j_shapedirs[0][0]",
            ),
        ]
        for name, payload, position in cases:
            with self.subTest(name=name):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    json.dump(payload, f)
                    path = f.name
                with self.assertRaises(ValueError) as cm:
                    smpl.load_template(path)
                self.assertIn(position, str(cm.exception))
                self.assertIn("float32", str(cm.exception))

    def test_load_template_accepts_float32_max(self):
        flt_max = 3.4028234663852886e38
        points = [list(p) for p in smpl.J_TEMPLATE]
        points[0] = [flt_max, -flt_max, 0.0]
        basis = [[0.0, 0.0, 0.0] for _ in range(24)]
        basis[0] = [flt_max, 0.0, 0.0]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"j_template": points, "j_shapedirs": [basis]}, f)
            path = f.name
        tpl = smpl.load_template(path)
        self.assertEqual(tpl["j_template"][0], (flt_max, -flt_max, 0.0))
        self.assertEqual(tpl["j_shapedirs"][0][0], (flt_max, 0.0, 0.0))

    def test_validate_template_dict_accepts_producer_shapes(self):
        # The accepted side of the template pass-through contract,
        # pinned: what load_template returns (tuples, defaulted
        # shapedirs), a hand-built dict in the same shape (lists or
        # tuples, with or without a name — test_mesh.py's
        # custom-template case builds one), and the built-in defaults
        # wrapped as a dict all pass, and the check does not mutate
        # the dict.
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"j_template": [list(p) for p in smpl.J_TEMPLATE]}, f)
            path = f.name
        candidates = [
            smpl.load_template(path),
            {"j_template": [list(p) for p in smpl.J_TEMPLATE],
             "j_shapedirs": [[list(p) for p in basis]
                             for basis in smpl.J_SHAPEDIRS]},
            {"name": "hand_built",
             "j_template": smpl.J_TEMPLATE,
             "j_shapedirs": smpl.J_SHAPEDIRS},
            {"j_template": smpl.J_TEMPLATE, "j_shapedirs": smpl.J_SHAPEDIRS},
        ]
        for cand in candidates:
            snapshot = repr(cand)
            self.assertIsNone(smpl.validate_template_dict(cand))
            self.assertEqual(repr(cand), snapshot)

    def test_validate_template_dict_rejects_malformed(self):
        # The dict-boundary mirror of the load_template rejection
        # tables above: every class the loader rejects in JSON is
        # rejected here too, plus the dict-only classes the consumers
        # otherwise met as silent corruption (an extra joint point or
        # a 4-component point silently dropped, an empty j_shapedirs
        # silently disabling shape variation) or as a bare KeyError /
        # IndexError (missing keys, a short template).
        valid_points = [list(p) for p in smpl.J_TEMPLATE]
        valid_basis = [[0.0, 0.0, 0.0] for _ in range(24)]

        def tpl(**over):
            t = {"j_template": valid_points, "j_shapedirs": [valid_basis]}
            t.update(over)
            return t

        cases = [
            ("not_a_dict", [1, 2, 3], "dict"),
            ("missing_j_template", {"j_shapedirs": [valid_basis]}, "j_template"),
            ("missing_j_shapedirs", {"j_template": valid_points}, "j_shapedirs"),
            ("short_template", tpl(j_template=valid_points[:-1]), "j_template"),
            ("long_template",
             tpl(j_template=valid_points + [[0.0, 0.0, 0.0]]), "j_template"),
            ("scalar_point", tpl(j_template=[0.0] + valid_points[1:]), "j_template[0]"),
            ("short_point",
             tpl(j_template=[[0.0, 0.0]] + valid_points[1:]), "j_template[0]"),
            ("long_point",
             tpl(j_template=[[0.0, 0.0, 0.0, 0.0]] + valid_points[1:]), "j_template[0]"),
            ("nonfinite_point",
             tpl(j_template=[[float("nan"), 0.0, 0.0]] + valid_points[1:]), "j_template[0]"),
            ("inf_point",
             tpl(j_template=[[float("inf"), 0.0, 0.0]] + valid_points[1:]), "j_template[0]"),
            ("bool_point",
             tpl(j_template=[[True, 0.0, 0.0]] + valid_points[1:]), "j_template[0]"),
            ("beyond_float32",
             tpl(j_template=[[1e300, 0.0, 0.0]] + valid_points[1:]), "float32"),
            ("empty_shapedirs", tpl(j_shapedirs=[]), "j_shapedirs"),
            ("scalar_shapedirs_basis", tpl(j_shapedirs=[0.0]), "j_shapedirs[0]"),
            ("short_shapedirs_basis",
             tpl(j_shapedirs=[valid_basis[:-1]]), "j_shapedirs[0]"),
            ("nonfinite_shapedirs_point",
             tpl(j_shapedirs=[[[float("nan"), 0.0, 0.0]] + valid_basis[1:]]),
             "j_shapedirs[0][0]"),
        ]
        for name, payload, marker in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    smpl.validate_template_dict(payload)
                self.assertIn(marker, str(ctx.exception))

    def test_fit_defaults_missing_template_name(self):
        # load_template defaults a missing name instead of rejecting
        # it; fit applies the same default to a caller-supplied dict
        # rather than failing with a bare KeyError.
        tpl = {"j_template": smpl.J_TEMPLATE, "j_shapedirs": smpl.J_SHAPEDIRS}
        res = smpl.fit(Skeleton(100, 100), template=tpl)
        self.assertEqual(res["model_source"], "external_smpl_template")


if __name__ == "__main__":
    unittest.main()
