"""Tests for 3D ground-contact / foot-locking and multi-person animated 3D scenes."""

import base64
import json
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

from slice import __main__ as cli
from slice import anim3d, bitmap, evaluate, knowledge, pipeline, rest, scene3d, softbody


def _composite_two_people(pose_a: str, pose_b: str) -> bitmap.Bitmap:
    a, _ = evaluate.draw_case(pose=pose_a)
    b, _ = evaluate.draw_case(pose=pose_b)
    w = a.width + b.width + 60
    h = max(a.height, b.height)
    px = bytearray((240, 240, 240, 255)) * (w * h)
    for y in range(a.height):
        for x in range(a.width):
            p = a.get(x, y)
            if p != (255, 255, 255, 255) and p[3] > 0:
                i = (y * w + x) * 4
                px[i:i + 4] = bytes(p)
    ox = a.width + 60
    for y in range(b.height):
        for x in range(b.width):
            p = b.get(x, y)
            if p != (255, 255, 255, 255) and p[3] > 0:
                i = (y * w + (ox + x)) * 4
                px[i:i + 4] = bytes(p)
    return bitmap.Bitmap(w, h, bytes(px))


class TestFootLockAndAnimatedScene3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skels_single = []
        for pose in ("stand", "arms_up", "stand"):
            bmp, _ = evaluate.draw_case(pose=pose)
            cls.skels_single.append(pipeline.ESTIMATOR.estimate(bmp, "adult"))

        cls.two_frames_bmps = [
            _composite_two_people("stand", "arms_up"),
            _composite_two_people("arms_up", "stand"),
            _composite_two_people("stand", "arms_up"),
        ]
        cls.two_frames_skels = [
            pipeline.ESTIMATOR.estimate_multi(b, "adult", top_k=2)
            for b in cls.two_frames_bmps
        ]

    def test_lock_feet_eliminates_penetration_and_reduces_slide(self):
        clip = anim3d.fit_sequence(self.skels_single, fps=12.0, smooth_window=1)
        # Inject deliberate floor penetration (-0.18m) and horizontal stance drift (+0.025m/frame).
        for idx, fr in enumerate(clip["frames"]):
            fr["transl"] = [
                round(fr["transl"][0] + 0.025 * idx, 5),
                round(fr["transl"][1] - 0.18, 5),
                round(fr["transl"][2] + 0.015 * idx, 5),
            ]
        locked = anim3d.lock_feet_and_ground(clip, ground_y=0.0)
        fl = locked["foot_lock"]
        self.assertTrue(fl["enabled"])
        self.assertEqual(fl["state"], "predicted")
        self.assertGreater(fl["floor_penetration_before_m"], 0.1)
        self.assertLessEqual(fl["floor_penetration_after_m"], 1e-4)
        self.assertGreater(fl["foot_slide_before_m"], 0.01)
        self.assertLess(fl["foot_slide_after_m"], fl["foot_slide_before_m"])

    def test_animated_scene_gltf_merges_softbody_targets_and_weights(self):
        anim_scene = scene3d.reconstruct_animated_scene(
            self.two_frames_skels, fps=12.0, smooth_window=3, lock_feet=True
        )
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "animated scene calibration fixture"
        neural = softbody.NeuralConstitutiveModel.from_dict(raw_model)
        doc = scene3d.to_animated_scene_gltf(
            anim_scene, include_softbody=True, softbody_substeps=1,
            neural_model=neural,
        )
        self.assertEqual(len(doc["meshes"]), 2)
        for mesh_doc in doc["meshes"]:
            prim = mesh_doc["primitives"][0]
            self.assertEqual(len(prim["targets"]), anim_scene["n_frames"])
            self.assertTrue(
                mesh_doc["extras"]["targetNames"][0].startswith("SoftBodyFrame")
            )
        weight_channels = [
            ch for ch in doc["animations"][0]["channels"]
            if ch["target"]["path"] == "weights"
        ]
        self.assertEqual(len(weight_channels), 2)
        reports = doc["asset"]["extras"]["neural_surrogate_softbody"]
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(
            r["neural_model"]["provenance"] == "animated scene calibration fixture"
            for r in reports
        ))

    def test_reconstruct_animated_scene_tracks_swapped_order(self):
        # Deliberately reverse frame 1's detection order to test track identity persistence.
        swapped = [
            list(self.two_frames_skels[0]),
            list(reversed(self.two_frames_skels[1])),
            list(self.two_frames_skels[2]),
        ]
        anim_scene = scene3d.reconstruct_animated_scene(
            swapped, fps=12.0, smooth_window=3, lock_feet=True
        )
        self.assertEqual(anim_scene["schema"], "slice.scene3d.anim/1.0")
        self.assertEqual(anim_scene["state"], "predicted")
        self.assertEqual(anim_scene["person_count"], 2)
        self.assertEqual(anim_scene["n_frames"], 3)
        p0, p1 = anim_scene["people"]
        # Person_01 is leftmost (negative/smaller X), Person_02 is rightmost.
        self.assertLess(p0["world_offset_m"][0], p1["world_offset_m"][0])
        self.assertTrue(p0["foot_lock"]["enabled"])
        self.assertTrue(p1["foot_lock"]["enabled"])

    def test_export_animated_scene_glb_and_gltf_structure(self):
        anim_scene = scene3d.reconstruct_animated_scene(
            self.two_frames_skels, fps=12.0, smooth_window=3, lock_feet=True
        )
        blob = scene3d.export_animated_scene_glb(anim_scene)
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(blob))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        doc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(len(doc["skins"]), 2)
        self.assertEqual(len(doc["meshes"]), 2)
        self.assertEqual(len(doc["animations"]), 1)
        # 2 people * (1 root translation + 24 joint rotations) = 50 channels
        self.assertEqual(len(doc["animations"][0]["channels"]), 50)
        self.assertEqual(doc["asset"]["extras"]["state"], "predicted")

    def test_cli_and_rest_animated_scene_and_foot_lock(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            b64_frames = []
            for idx, bmp in enumerate(self.two_frames_bmps):
                png = bitmap.encode_png(bmp)
                p = os.path.join(td, f"f{idx}.png")
                with open(p, "wb") as f:
                    f.write(png)
                paths.append(p)
                b64_frames.append(base64.b64encode(png).decode("ascii"))

            out_glb = os.path.join(td, "scene_anim.glb")
            rc = cli.main(["scene3d", *paths, "--fps", "12", "-o", out_glb])
            self.assertEqual(rc, 0)
            self.assertGreater(os.path.getsize(out_glb), 10000)

            out_anim = os.path.join(td, "single_locked.glb")
            rc2 = cli.main(["anim3d", paths[0], paths[1], "--lock-feet", "-o", out_anim])
            self.assertEqual(rc2, 0)
            self.assertGreater(os.path.getsize(out_anim), 5000)

            rest.Handler.store = knowledge.KnowledgeStore(td)
            rest.Handler.token = None
            rest.Handler.metering = None
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), rest.Handler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                body = json.dumps({"frames": b64_frames, "fps": 12, "smooth": 3}).encode("utf-8")
                req = Request(
                    f"http://127.0.0.1:{port}/scene3d?format=glb",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=45) as resp:
                    self.assertEqual(resp.status, 200)
                    blob = resp.read()
                self.assertEqual(blob[:4], b"glTF")

                req2 = Request(
                    f"http://127.0.0.1:{port}/anim3d?format=json&lock_feet=1",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req2, timeout=45) as resp:
                    self.assertEqual(resp.status, 200)
                    doc = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(doc["foot_lock"]["enabled"])
                self.assertLessEqual(doc["foot_lock"]["floor_penetration_after_m"], 1e-4)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_blender_two_person_animated_glb_import(self):
        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")

        anim_scene = scene3d.reconstruct_animated_scene(
            self.two_frames_skels, fps=12.0, smooth_window=1, lock_feet=True
        )
        with tempfile.TemporaryDirectory() as td:
            glb_path = os.path.join(td, "two_people_anim.glb")
            with open(glb_path, "wb") as f:
                f.write(scene3d.export_animated_scene_glb(anim_scene))

            script = os.path.join(td, "check.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy, json, sys\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={glb_path!r})\n"
                    "arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "meshes = [o for o in bpy.data.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]\n"
                    "assert len(arms) == 2, f'expected 2 armatures, got {len(arms)}'\n"
                    "assert len(meshes) == 2, f'expected 2 skinned meshes, got {len(meshes)}'\n"
                    "for a in arms:\n"
                    "    assert len(a.data.bones) == 24, f'expected 24 bones, got {len(a.data.bones)}'\n"
                    "bpy.context.scene.frame_set(1)\n"
                    "bpy.context.view_layer.update()\n"
                    "f1 = {a.name: [list(b.matrix.translation) for b in a.pose.bones] for a in arms}\n"
                    "bpy.context.scene.frame_set(2)\n"
                    "bpy.context.view_layer.update()\n"
                    "f2 = {a.name: [list(b.matrix.translation) for b in a.pose.bones] for a in arms}\n"
                    "diffs = {}\n"
                    "for name in f1:\n"
                    "    d = sum(((a-b)**2)**0.5 for p, q in zip(f1[name], f2[name]) for a, b in zip(p, q))\n"
                    "    diffs[name] = round(d, 4)\n"
                    "print('BLENDER_ANIM_SCENE_OK', json.dumps({'armatures': len(arms), 'meshes': len(meshes), 'diffs': diffs}))\n"
                    "for name, d in diffs.items():\n"
                    "    assert d > 0.01, f'armature {name} did not animate between frames 1 and 2 (diff={d})'\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_ANIM_SCENE_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
