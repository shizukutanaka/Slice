"""Tests for slice.anim3d (multi-frame 3D animation, GLB, 3D BVH, and Blender import)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from slice import anim3d, evaluate, mesh, pose, smpl
from slice.skeleton import Joint, PREDICTED, Skeleton

_BLENDER = os.environ.get("BLENDER_BIN") or shutil.which("blender")


def _waving_sequence(n_frames: int = 5) -> list[Skeleton]:
    """Synthetic sequence where the right arm rises from side to overhead."""
    bmp, _ = evaluate.draw_case()
    base = pose.HeuristicPoseEstimator().estimate(bmp)
    sh = base.joints["shoulder_r"]
    el = base.joints["elbow_r"]
    wr = base.joints["wrist_r"]
    l_up = math.hypot(el.x - sh.x, el.y - sh.y)
    l_lo = math.hypot(wr.x - el.x, wr.y - el.y)

    seq: list[Skeleton] = []
    for i in range(n_frames):
        t = i / float(max(1, n_frames - 1))
        # Rotate right arm from downward (+90 deg) to raised (-45 deg) in image space
        ang = math.radians(85.0 - 130.0 * t)
        ex = sh.x + l_up * math.cos(ang)
        ey = sh.y + l_up * math.sin(ang)
        wx = ex + l_lo * math.cos(ang - 0.15)
        wy = ey + l_lo * math.sin(ang - 0.15)

        sk = Skeleton(base.image_width, base.image_height)
        sk.orientation = dict(base.orientation or {})
        sk.body_model = dict(base.body_model or {})
        for name, j in base.joints.items():
            if name == "elbow_r":
                sk.set(Joint(name, ex, ey, j.confidence, state=j.state, basis=j.basis))
            elif name == "wrist_r":
                sk.set(Joint(name, wx, wy, j.confidence, state=j.state, basis=j.basis))
            else:
                sk.set(Joint(name, j.x, j.y, j.confidence, state=j.state, basis=j.basis))
        seq.append(sk)
    return seq


class TestAnim3d(unittest.TestCase):
    def test_euler_zxy_roundtrip(self):
        for rz, rx, ry in (
            (0.0, 0.0, 0.0),
            (35.0, -20.0, 50.0),
            (-120.0, 40.0, -75.0),
            (15.0, 89.99, 0.0),
        ):
            R = anim3d.euler_zxy_deg_to_rotmat(rz, rx, ry)
            rz2, rx2, ry2 = anim3d.rotmat_to_euler_zxy_deg(R)
            R2 = anim3d.euler_zxy_deg_to_rotmat(rz2, rx2, ry2)
            for r in range(3):
                for c in range(3):
                    self.assertAlmostEqual(R[r][c], R2[r][c], places=4)

    def test_fit_sequence_and_glb_structure(self):
        seq = _waving_sequence(5)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=3, iterations=6)
        self.assertEqual(clip["state"], PREDICTED)
        self.assertEqual(clip["n_frames"], 5)
        self.assertEqual(len(clip["betas"]), smpl.NUM_BETAS)
        self.assertEqual(len(clip["frames"]), 5)

        # Quaternion sign continuity across consecutive frames
        for i in range(1, len(clip["frames"])):
            for j in range(smpl.NUM_JOINTS):
                q0 = clip["frames"][i - 1]["quats"][j]
                q1 = clip["frames"][i]["quats"][j]
                dot = sum(a * b for a, b in zip(q0, q1))
                self.assertGreaterEqual(dot, -1e-5)

        doc = anim3d.to_animated_gltf(clip)
        self.assertEqual(doc["asset"]["version"], "2.0")
        self.assertEqual(len(doc["animations"]), 1)
        anim = doc["animations"][0]
        # 1 root translation + 24 joint rotations
        self.assertEqual(len(anim["channels"]), 25)
        self.assertEqual(len(anim["samplers"]), 25)

        glb = anim3d.export_animated_glb(clip)
        magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))
        json_len, json_type = struct.unpack_from("<II", glb, 12)
        self.assertEqual(json_type, 0x4E4F534A)
        self.assertEqual(json_len % 4, 0)
        parsed = json.loads(glb[20:20 + json_len].decode("utf-8"))
        self.assertNotIn("uri", parsed["buffers"][0])
        self.assertEqual(len(parsed["animations"]), 1)

    def test_bvh_3d_export_and_report(self):
        seq = _waving_sequence(4)
        clip = anim3d.fit_sequence(seq, fps=20.0, smooth_window=1, iterations=6)
        text = anim3d.export_bvh_3d(clip)
        self.assertIn("ROOT pelvis", text)
        self.assertIn("Frames: 4", text)
        self.assertIn("Frame Time: 0.050000", text)
        motion_lines = text.split("Frame Time: 0.050000\n", 1)[1].strip().splitlines()
        self.assertEqual(len(motion_lines), 4)
        # 6 root channels + 23 * 3 joint channels = 75 floats per frame
        for row in motion_lines:
            self.assertEqual(len(row.split()), 75)
        rep = anim3d.bvh_3d_report(clip)
        self.assertEqual(rep["state"], PREDICTED)
        self.assertEqual(rep["n_frames"], 4)
        self.assertEqual(len(rep["joints"]), 24)

    def test_single_frame_mesh_glb(self):
        bmp, _ = evaluate.draw_case()
        skel = pose.HeuristicPoseEstimator().estimate(bmp)
        fit_res = smpl.fit(skel, iterations=6)
        glb = mesh.export_skinned_glb(fit_res)
        magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))

    @unittest.skipUnless(_BLENDER, "Blender not found; set BLENDER_BIN")
    def test_blender_animated_glb_and_bvh3d_import(self):
        seq = _waving_sequence(5)
        clip = anim3d.fit_sequence(seq, fps=24.0, smooth_window=1, iterations=8)
        with tempfile.TemporaryDirectory() as directory:
            glb_path = os.path.join(directory, "wave.glb")
            bvh_path = os.path.join(directory, "wave_3d.bvh")
            report = Path(directory) / "blender-anim-report.json"
            with open(glb_path, "wb") as f:
                f.write(anim3d.export_animated_glb(clip))
            with open(bvh_path, "w", encoding="utf-8") as f:
                f.write(anim3d.export_bvh_3d(clip))

            code = f"""\
import bpy
import json
from pathlib import Path

# 1. Animated GLB import
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 24
res = bpy.ops.import_scene.gltf(filepath={glb_path!r})
if res != {{"FINISHED"}}:
    raise RuntimeError(f"GLB import returned {{res}}")
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
mesh_obj = next(
    o for o in bpy.context.scene.objects
    if o.type == "MESH" and o.name != "Icosphere"
)
f_start, f_end = arm.animation_data.action.frame_range
bpy.context.scene.frame_set(int(round(f_start)))
bpy.context.view_layer.update()
rw_start = list(arm.matrix_world @ arm.pose.bones["right_wrist"].head)
deps = bpy.context.evaluated_depsgraph_get()
ev0 = mesh_obj.evaluated_get(deps)
me0 = ev0.to_mesh()
v0 = [list(mesh_obj.matrix_world @ v.co) for v in me0.vertices]
ev0.to_mesh_clear()

bpy.context.scene.frame_set(int(round(f_end)))
bpy.context.view_layer.update()
rw_end = list(arm.matrix_world @ arm.pose.bones["right_wrist"].head)
deps = bpy.context.evaluated_depsgraph_get()
ev1 = mesh_obj.evaluated_get(deps)
me1 = ev1.to_mesh()
v1 = [list(mesh_obj.matrix_world @ v.co) for v in me1.vertices]
ev1.to_mesh_clear()

max_disp = max(
    ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
    for a, b in zip(v0, v1)
)
glb_info = {{
    "n_bones": len(arm.data.bones),
    "frame_range": [f_start, f_end],
    "right_wrist_start": rw_start,
    "right_wrist_end": rw_end,
    "max_vertex_disp_m": max_disp,
}}

# 2. Multi-frame 3D BVH import
bpy.ops.wm.read_factory_settings(use_empty=True)
res_bvh = bpy.ops.import_anim.bvh(
    filepath={bvh_path!r},
    target="ARMATURE", frame_start=1,
    axis_forward="-Z", axis_up="Y",
)
if res_bvh != {{"FINISHED"}}:
    raise RuntimeError(f"BVH3D import returned {{res_bvh}}")
bvh_arm = bpy.context.object
bf0, bf1 = bvh_arm.animation_data.action.frame_range
bpy.context.scene.frame_set(int(round(bf0)))
bw0 = list(bvh_arm.matrix_world @ bvh_arm.pose.bones["right_wrist"].head)
bpy.context.scene.frame_set(int(round(bf1)))
bw1 = list(bvh_arm.matrix_world @ bvh_arm.pose.bones["right_wrist"].head)
bvh_disp = ((bw0[0] - bw1[0]) ** 2 + (bw0[1] - bw1[1]) ** 2 + (bw0[2] - bw1[2]) ** 2) ** 0.5
bvh_info = {{
    "n_bones": len(bvh_arm.data.bones),
    "frame_range": [bf0, bf1],
    "right_wrist_disp_m": bvh_disp,
}}

Path({str(report)!r}).write_text(
    json.dumps({{"glb": glb_info, "bvh": bvh_info}}), encoding="utf-8"
)
"""
            proc = subprocess.run(
                [_BLENDER, "--background", "--factory-startup",
                 "--python-exit-code", "1", "--python-expr", code],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=90,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout)
            data = json.loads(report.read_text(encoding="utf-8"))

        g = data["glb"]
        b = data["bvh"]
        self.assertEqual(g["n_bones"], 24)
        self.assertGreater(g["frame_range"][1], g["frame_range"][0])
        # Right wrist rises in Blender +Z as the arm waves up
        self.assertGreater(g["right_wrist_end"][2] - g["right_wrist_start"][2], 0.20)
        self.assertGreater(g["max_vertex_disp_m"], 0.20)

        self.assertEqual(b["n_bones"], 24)
        self.assertEqual(b["frame_range"], [1.0, 5.0])
        self.assertGreater(b["right_wrist_disp_m"], 0.20)


if __name__ == "__main__":
    unittest.main()
