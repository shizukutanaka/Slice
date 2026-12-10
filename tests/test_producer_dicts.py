"""Regression tests: producer-side dict inputs (depth_result et al.).

The dict-boundary rounds validated the *consumer* dicts (template /
fit / scene / clip / mesh). The producer-side inputs were left over:
`smpl.fit(depth_result=...)` and the texture bake read a
caller-supplied depth result with no shape check at all, and
`Camera3D.from_dict` rebuilt a camera from an unchecked dict. A NaN
joint coordinate propagated into a NaN fit presented as a normal
result, a non-finite `px_per_m` silently dropped or corrupted the
reprojection error, missing keys escaped as bare KeyError /
TypeError / AttributeError, and a NaN focal length produced NaN
projections from a supposedly calibrated camera. The entries now
check the dicts against the invariants the producers guarantee
(`depth.validate_depth_result`, and shape checks in `from_dict`).
"""

import copy
import math
import unittest

from slice import depth, evaluate, multiview3d, pipeline, smpl, texture3d
from slice.skeleton import OBSERVED, Joint, Skeleton

NAN = float("nan")
INF = float("inf")


def _gt_depth_result():
    """A hand-built depth result in the shape depth.estimate emits,
    following the ground-truth fixture pattern of test_smpl."""
    fk = smpl.forward_kinematics([0.5] + [0.0] * 9, [0.0] * 72)
    joints_m = {}
    skel = Skeleton(400, 400)
    for s_name, idx in smpl.SLICE_TO_SMPL.items():
        x, y, z = fk["joints"][idx]
        joints_m[s_name] = {
            "x": x, "y": y, "z": z,
            "xy_state": OBSERVED, "z_state": "predicted",
            "confidence": 0.95,
        }
        skel.set(Joint(s_name, 200.0 + x * 150.0, 200.0 - y * 150.0,
                       0.95, state=OBSERVED))
    return skel, {"estimator": "gt", "px_per_m": 150.0, "joints_m": joints_m}


class TestFitDepthResultValidation(unittest.TestCase):
    def test_fit_rejects_malformed_depth_result(self):
        skel, good = _gt_depth_result()

        def var(**kw):
            d = copy.deepcopy(good)
            d.update(kw)
            return d

        def entry(**kw):
            d = copy.deepcopy(good)
            d["joints_m"]["pelvis"].update(kw)
            return d

        def drop(axis):
            d = copy.deepcopy(good)
            del d["joints_m"]["pelvis"][axis]
            return d

        cases = [
            ("non_dict_list", [1, 2, 3]),
            ("non_dict_string", "depth"),
            ("empty_dict", {}),
            ("missing_joints_m", {"estimator": "gt", "px_per_m": 150.0}),
            ("joints_px_key_only",
             {"joints": good["joints_m"], "px_per_m": 150.0}),
            ("joints_m_list", var(joints_m=[1, 2, 3])),
            ("entry_list", var(joints_m={"pelvis": [0.0, 1.0, 0.0]})),
            ("missing_x", drop("x")),
            ("missing_z", drop("z")),
            ("nan_x", entry(x=NAN)),
            ("inf_y", entry(y=INF)),
            ("string_x", entry(x="0.25")),
            ("none_x", entry(x=None)),
            ("bool_x", entry(x=True)),
            ("beyond_float32_x", entry(x=1e308)),
            ("nan_confidence", entry(confidence=NAN)),
            ("string_confidence", entry(confidence="high")),
            ("bool_confidence", entry(confidence=True)),
            ("nonstring_xy_state", entry(xy_state=7)),
            ("px_per_m_string", var(px_per_m="wide")),
            ("px_per_m_nan", var(px_per_m=NAN)),
            ("px_per_m_inf", var(px_per_m=INF)),
            ("px_per_m_bool", var(px_per_m=True)),
        ]
        for name, d in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    smpl.fit(skel, depth_result=d, iterations=0)

    def test_fit_accepts_producer_shapes(self):
        skel, good = _gt_depth_result()
        # the hand-built ground-truth shape (test_smpl's pattern)
        res = smpl.fit(skel, depth_result=good, iterations=3)
        self.assertLess(res["fit_error_m"], 0.03)

        # the multi-view producer's shape: entries carry no xy_state
        # and no confidence, and the result carries no px_per_m —
        # fit reads both with defaults, so validation must accept it
        mv_like = {
            "schema": "slice.multiview3d/1.0",
            "joints_m": {
                name: {"x": e["x"], "y": e["y"], "z": e["z"],
                       "state": OBSERVED, "z_state": OBSERVED,
                       "n_views": 2}
                for name, e in good["joints_m"].items()
            },
        }
        res = smpl.fit(skel, depth_result=mv_like, iterations=0)
        self.assertIsNotNone(res["fit_error_m"])
        self.assertIsNone(res["reprojection_error_px"])

        # a genuine depth.estimate result
        res = smpl.fit(skel, depth_result=depth.estimate(skel), iterations=0)
        self.assertIsNotNone(res["fit_error_m"])

        # an empty-but-well-formed joints_m is the honest neutral fit
        res = smpl.fit(skel, depth_result={"joints_m": {}}, iterations=0)
        self.assertIsNone(res["fit_error_m"])
        self.assertIn("no mapped joints", res["basis"])

    def test_validate_depth_result_does_not_mutate(self):
        _, good = _gt_depth_result()
        snapshot = copy.deepcopy(good)
        depth.validate_depth_result(good)
        self.assertEqual(good, snapshot)


class TestBakeDepthResultValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp, _ = evaluate.draw_case(pose="stand")
        cls.skel = pipeline.ESTIMATOR.estimate(cls.bmp, "adult")
        cls.d_res = depth.estimate(cls.skel, model="adult")
        cls.fit_res = smpl.fit(cls.skel, depth_result=cls.d_res, iterations=0)

    def test_bake_rejects_malformed_depth_result(self):
        def var(**kw):
            d = dict(self.d_res)
            d.update(kw)
            return d

        def nan_joint():
            d = copy.deepcopy(self.d_res)
            name = next(iter(d["joints_m"]))
            d["joints_m"][name]["x"] = NAN
            return d

        cases = [
            ("non_dict", [1, 2, 3]),
            ("missing_joints_m", {"px_per_m": 100.0}),
            ("px_per_m_string", var(px_per_m="wide")),
            ("px_per_m_nan", var(px_per_m=NAN)),
            ("px_per_m_inf", var(px_per_m=INF)),
            ("nan_joint_coordinate", nan_joint()),
        ]
        for name, d in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    texture3d.bake_texture_from_image(
                        self.bmp, self.skel, self.fit_res,
                        depth_result=d, size=64,
                    )

    def test_bake_accepts_genuine_depth_result(self):
        tex = texture3d.bake_texture_from_image(
            self.bmp, self.skel, self.fit_res,
            depth_result=self.d_res, size=64,
        )
        self.assertEqual(tex["width"], 64)
        self.assertTrue(tex["png_bytes"].startswith(b"\x89PNG\r\n\x1a\n"))


class TestCameraFromDictValidation(unittest.TestCase):
    def setUp(self):
        self.cam = multiview3d.orbit_rig(2)[0]
        self.good = self.cam.to_dict()

    def test_from_dict_rejects_malformed(self):
        def var(**kw):
            d = dict(self.good)
            d.update(kw)
            return d

        def drop(key):
            d = dict(self.good)
            del d[key]
            return d

        cases = [
            ("non_dict", [1, 2, 3]),
            ("missing_fx", drop("fx")),
            ("missing_R", drop("R")),
            ("missing_t", drop("t")),
            ("nan_fx", var(fx=NAN)),
            ("inf_fy", var(fy=INF)),
            ("negative_fx", var(fx=-300.0)),
            ("zero_fy", var(fy=0.0)),
            ("string_fx", var(fx="300")),
            ("bool_cx", var(cx=True)),
            ("nan_cy", var(cy=NAN)),
            ("negative_width", var(width=-5)),
            ("zero_height", var(height=0)),
            ("float_width", var(width=640.9)),
            ("bool_height", var(height=True)),
            ("R_two_rows", var(R=self.good["R"][:2])),
            ("R_rows_of_two", var(R=[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])),
            ("R_nan", var(R=[[NAN, 0.0, 0.0]] + self.good["R"][1:])),
            ("R_string", var(R="identity")),
            ("t_len_two", var(t=[0.0, 0.0])),
            ("t_inf", var(t=[0.0, INF, 0.0])),
        ]
        for name, d in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    multiview3d.Camera3D.from_dict(d)

    def test_from_dict_round_trip(self):
        rt = multiview3d.Camera3D.from_dict(self.good)
        # to_dict rounds to 4/6 decimals; from_dict must rebuild
        # exactly the values the dict carries
        self.assertEqual(rt.fx, self.good["fx"])
        self.assertEqual(rt.width, self.cam.width)
        self.assertEqual(rt.R, tuple(tuple(r) for r in self.good["R"]))
        self.assertEqual(rt.t, tuple(self.good["t"]))
        u, v, z = rt.project((0.0, 0.9, 0.0))
        self.assertTrue(all(math.isfinite(c) for c in (u, v, z)))


if __name__ == "__main__":
    unittest.main()
