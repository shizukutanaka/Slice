"""Tests for multi-view 3D camera triangulation, outlier rejection, SMPL-24 fitting, and Blender 5.3.0."""

import math
import os
import shutil
import subprocess
import tempfile
import unittest

from slice import mesh, multiview3d, smpl
from slice.skeleton import Joint, OBSERVED, PREDICTED, Skeleton


def _project_smpl_to_skeleton(cam: multiview3d.Camera3D, joints_3d, *, drop=()):
    """Project SMPL-24 3D joint positions into a Slice 2D Skeleton for `cam`."""
    joints = {}
    for slice_name, smpl_idx in smpl.SLICE_TO_SMPL.items():
        if slice_name in drop:
            continue
        u, v, zc = cam.project(joints_3d[smpl_idx])
        if zc > 0:
            joints[slice_name] = Joint(
                name=slice_name, x=u, y=v, confidence=0.95, state=OBSERVED
            )
    return Skeleton(image_width=cam.width, image_height=cam.height, joints=joints)


class TestMultiView3D(unittest.TestCase):
    def test_camera_roundtrip_and_submillimeter_triangulation(self):
        cams = multiview3d.orbit_rig(n_views=3, radius=3.5, height=1.1, target=(0.0, 0.9, 0.0))
        # Verify Camera3D serialization round-trip
        cam0_rt = multiview3d.Camera3D.from_dict(cams[0].to_dict())
        self.assertAlmostEqual(cam0_rt.fx, cams[0].fx, places=3)

        gt = (0.37, 1.24, -0.28)
        obs = [c.project(gt)[:2] for c in cams]
        res = multiview3d.triangulate_point(cams, obs)
        self.assertEqual(res["state"], OBSERVED)
        self.assertTrue(res["cheirality_ok"])
        self.assertLess(res["reproj_error_px"], 1e-3)
        self.assertGreater(res["triangulation_angle_deg"], 60.0)
        err_m = math.dist(res["xyz"], gt)
        self.assertLess(err_m, 1e-4, f"triangulation error too large: {err_m}m")

    def test_leave_one_out_outlier_rejection(self):
        cams = multiview3d.orbit_rig(n_views=3, radius=3.0, height=1.0)
        gt = (-0.25, 0.85, 0.15)
        obs = [c.project(gt)[:2] for c in cams]
        # Corrupt view 2 with a 140-pixel gross outlier
        obs[2] = (obs[2][0] + 140.0, obs[2][1] - 90.0)
        res = multiview3d.triangulate_point(cams, obs, max_reproj_px=15.0)
        self.assertEqual(res["state"], OBSERVED)
        self.assertEqual(res["n_views"], 2)
        self.assertEqual(res["inlier_views"], [0, 1])
        self.assertLess(math.dist(res["xyz"], gt), 1e-3)

    def test_multiview_smpl_fit_occlusion_honesty_and_blender_glb(self):
        # Ground-truth posed SMPL-24 skeleton
        betas_gt = [0.4, -0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        thetas_gt = [0.0] * (smpl.NUM_JOINTS * 3)
        thetas_gt[16 * 3 + 2] = 0.55   # left shoulder raised
        thetas_gt[17 * 3 + 2] = -0.45  # right shoulder raised
        thetas_gt[4 * 3 + 0] = 0.35    # left knee flexed
        fk_gt = smpl.forward_kinematics(betas_gt, thetas_gt, transl=(0.1, 0.95, -0.05))
        gt_joints = fk_gt["joints"]

        cams = multiview3d.orbit_rig(n_views=3, radius=3.4, height=1.0, target=(0.1, 0.95, -0.05))
        # Occlude wrist_r in views 1 and 2 so it only appears in view 0 (must fall back to predicted)
        skels = [
            _project_smpl_to_skeleton(cams[0], gt_joints),
            _project_smpl_to_skeleton(cams[1], gt_joints, drop=("wrist_r",)),
            _project_smpl_to_skeleton(cams[2], gt_joints, drop=("wrist_r",)),
        ]

        mv = multiview3d.triangulate_skeletons(cams, skels)
        self.assertEqual(mv["schema"], "slice.multiview3d/1.0")
        self.assertEqual(mv["state"], OBSERVED)
        self.assertGreaterEqual(mv["triangulated_count"], 12)
        self.assertLess(mv["mean_reproj_error_px"], 0.05)

        # Verify sub-millimeter accuracy on triangulated joints and predicted fallback on occluded joint
        self.assertEqual(mv["joints_3d"]["wrist_r"]["state"], PREDICTED)
        for sname, sidx in smpl.SLICE_TO_SMPL.items():
            if sname == "wrist_r":
                continue
            j3 = mv["joints_3d"][sname]
            self.assertEqual(j3["state"], OBSERVED)
            err = math.dist((j3["x"], j3["y"], j3["z"]), gt_joints[sidx])
            self.assertLess(err, 1e-3, f"joint {sname} error {err}m")

        # Full multi-view SMPL-24 fit -> skinned GLB -> Blender 5.3.0 import check
        fit = multiview3d.fit_multiview(cams, skels)
        self.assertIn("multiview", fit)
        self.assertEqual(fit["multiview"]["n_views"], 3)
        self.assertEqual(fit["state"], PREDICTED)

        glb = mesh.export_skinned_glb(fit)
        self.assertEqual(glb[:4], b"glTF")

        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "multiview.glb")
            with open(p, "wb") as f:
                f.write(glb)
            script = os.path.join(td, "check_mv.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={p!r})\n"
                    "arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "assert len(arms) == 1 and len(arms[0].data.bones) == 24\n"
                    "print('BLENDER_MULTIVIEW_OK', len(arms[0].data.bones))\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_MULTIVIEW_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
