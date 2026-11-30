"""Tests for slice.depth — monocular 3D geometric depth estimation."""

import math
import unittest

from slice import depth, evaluate, pose
from slice.skeleton import OBSERVED, PREDICTED, Joint, Skeleton


def _standing_skeleton(
    *,
    arm_foreshorten_l: float = 1.0,
    facing: str = "front",
    side: str = "",
    shoulder_scale: float = 1.0,
    foot_dy: float = 0.0,
) -> Skeleton:
    """Build a clean 2D skeleton with controlled foreshortening."""
    H = 200.0
    cx, py = 150.0, 150.0
    s = Skeleton(300, 320, orientation={"facing": facing, "side": side},
                 body_model={"name": "adult"})

    def add(name, x, y, state=OBSERVED, conf=0.9):
        s.set(Joint(name, x, y, conf, state=state, basis="synthetic"))

    add("pelvis", cx, py)
    add("spine", cx, py - 0.15 * H)
    add("chest", cx, py - 0.186 * H)
    add("neck", cx, py - 0.30 * H)
    add("head", cx, py - 0.396 * H)

    sw = 0.12 * H * shoulder_scale
    add("shoulder_l", cx - sw, py - 0.28 * H)
    add("shoulder_r", cx + sw, py - 0.28 * H)

    # Left arm: foreshorten upper arm and forearm by `arm_foreshorten_l`
    ua = 0.19 * H
    fa = 0.16 * H
    add("elbow_l", cx - sw - ua * arm_foreshorten_l, py - 0.28 * H)
    add("wrist_l", cx - sw - (ua + fa) * arm_foreshorten_l, py - 0.28 * H)
    add("elbow_r", cx + sw + ua, py - 0.28 * H)
    add("wrist_r", cx + sw + ua + fa, py - 0.28 * H)

    hw = 0.085 * H * shoulder_scale
    add("hip_l", cx - hw, py + 0.02 * H)
    add("hip_r", cx + hw, py + 0.02 * H)
    add("knee_l", cx - hw, py + 0.27 * H)
    add("knee_r", cx + hw, py + 0.27 * H)
    add("ankle_l", cx - hw, py + 0.49 * H)
    add("ankle_r", cx + hw, py + 0.49 * H)
    add("foot_l", cx - hw, py + 0.52 * H)
    add("foot_r", cx + hw, py + 0.52 * H + foot_dy)
    return s


class TestDepthEstimation(unittest.TestCase):
    def test_honesty_contract_and_reprojection(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)
        res = depth.estimate(skel)

        self.assertEqual(res["estimator"], "geometric_foreshortening")
        self.assertEqual(res["state"], PREDICTED)
        self.assertGreater(res["body_height_px"], 50.0)
        self.assertGreater(res["px_per_m"], 10.0)
        self.assertLess(res["reprojection_error_px"], 1e-4)
        self.assertEqual(set(res["joints"]), set(skel.joints))
        self.assertEqual(set(res["joints_m"]), set(skel.joints))

        for name, entry in res["joints"].items():
            self.assertEqual(entry["z_state"], PREDICTED)
            self.assertEqual(entry["xy_state"], skel.joints[name].state)
            self.assertIn("z_basis", entry)
            self.assertIn("sign_ambiguous", entry)
            self.assertGreaterEqual(entry["z_uncertainty_px"], 0.0)

    def test_foreshortened_arm_recovers_depth(self):
        # Left arm foreshortened to 50% of 2D length -> |dz| = L * sin(60 deg)
        skel = _standing_skeleton(arm_foreshorten_l=0.5)
        res = depth.estimate(skel)
        jl_e = res["joints"]["elbow_l"]
        jl_w = res["joints"]["wrist_l"]
        jr_w = res["joints"]["wrist_r"]

        self.assertGreater(abs(jl_e["z"]), 15.0)
        self.assertGreater(abs(jl_w["z"]), abs(jl_e["z"]))
        self.assertTrue(jl_w["sign_ambiguous"])
        self.assertGreater(jl_w["foreshortening"], 0.3)
        # Unforeshortened right arm stays near z=0
        self.assertLess(abs(jr_w["z"]), 5.0)

    def test_profile_view_separates_flanks_by_yaw(self):
        skel = _standing_skeleton(
            facing="right", shoulder_scale=0.25
        )
        res = depth.estimate(skel)
        self.assertGreater(res["camera_yaw_deg"], 50.0)
        zl = res["joints"]["shoulder_l"]["z"]
        zr = res["joints"]["shoulder_r"]["z"]
        self.assertGreater(zl - zr, 20.0)
        self.assertEqual(res["joints"]["shoulder_l"]["z_basis"], "body_yaw")
        self.assertFalse(res["joints"]["shoulder_l"]["sign_ambiguous"])

    def test_empty_skeleton_handled_cleanly(self):
        res = depth.estimate(Skeleton(100, 100))
        self.assertEqual(res["state"], PREDICTED)
        self.assertEqual(res["joints"], {})
        self.assertEqual(res["joints_m"], {})
        self.assertIsNone(res["body_height_px"])

    def test_pluggable_depth_estimator_port(self):
        class ConstantDepth(depth.DepthEstimator):
            name = "constant_stub"
            version = "0.1"

            def estimate(self, skel, *, bitmap=None, model=None):
                return {"estimator": self.name, "state": PREDICTED, "joints": {}}

        res = depth.estimate(Skeleton(64, 64), estimator=ConstantDepth())
        self.assertEqual(res["estimator"], "constant_stub")

    def test_metric_y_up_convention(self):
        skel = _standing_skeleton()
        res = depth.estimate(skel)
        jm = res["joints_m"]
        self.assertAlmostEqual(jm["pelvis"]["x"], 0.0, places=5)
        self.assertAlmostEqual(jm["pelvis"]["y"], 0.0, places=5)
        self.assertAlmostEqual(jm["pelvis"]["z"], 0.0, places=5)
        self.assertGreater(jm["head"]["y"], 0.4)
        self.assertLess(jm["ankle_l"]["y"], -0.5)
        # Image-left (_l) is -X, image-right (_r) is +X
        self.assertLess(jm["shoulder_l"]["x"], 0.0)
        self.assertGreater(jm["shoulder_r"]["x"], 0.0)


if __name__ == "__main__":
    unittest.main()
