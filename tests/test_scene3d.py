"""Tests for multi-person 3D scene reconstruction and combined GLB/glTF/OBJ export."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

from slice import __main__ as cli
from slice import bitmap, evaluate, pipeline, scene3d, smpl, softbody


def _blender_bin() -> str | None:
    for cand in (
        shutil.which("blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ):
        if cand and os.path.exists(cand):
            return cand
    return None


def _compose_two_people_png(scale_right: float = 0.72) -> bytes:
    """Create a clean 2-person group image: larger person left, smaller person right."""
    left_bmp, _ = evaluate.draw_case()
    right_bmp, _ = evaluate.draw_case(pose="arms_up")
    rw = max(40, int(right_bmp.width * scale_right))
    rh = max(60, int(right_bmp.height * scale_right))

    # Nearest-neighbor downscale for right person (simulating farther distance).
    r_pixels = bytearray(rw * rh * 4)
    for y in range(rh):
        sy = min(right_bmp.height - 1, int(y * right_bmp.height / rh))
        for x in range(rw):
            sx = min(right_bmp.width - 1, int(x * right_bmp.width / rw))
            src = (sy * right_bmp.width + sx) * 4
            dst = (y * rw + x) * 4
            r_pixels[dst:dst + 4] = right_bmp.data[src:src + 4]

    # Sample background color from top-left corner of left_bmp.
    bg = bytes(left_bmp.data[0:4])
    gap = 60
    W = left_bmp.width + rw + gap + 40
    H = max(left_bmp.height, rh) + 20
    canvas = bytearray(bg * (W * H))

    def blit(src_data, sw, sh, ox, oy):
        for y in range(sh):
            src_row = y * sw * 4
            dst_row = ((oy + y) * W + ox) * 4
            canvas[dst_row:dst_row + sw * 4] = src_data[src_row:src_row + sw * 4]

    blit(left_bmp.data, left_bmp.width, left_bmp.height, 20, H - left_bmp.height - 10)
    blit(r_pixels, rw, rh, 20 + left_bmp.width + gap, H - rh - 10)
    return bitmap.encode_png(bitmap.Bitmap(W, H, canvas))


class TestScene3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group_png = _compose_two_people_png(scale_right=0.72)
        cls.group_bmp = bitmap.decode(cls.group_png)
        cls.skels = pipeline.ESTIMATOR.estimate_multi(cls.group_bmp, "adult", top_k=4)

    def test_reconstruct_two_person_scene_geometry(self):
        self.assertEqual(len(self.skels), 2)
        scene = scene3d.reconstruct_scene(self.skels)
        self.assertEqual(scene["schema"], "slice.scene3d/1.0")
        self.assertEqual(scene["state"], "predicted")
        self.assertEqual(scene["person_count"], 2)
        self.assertEqual(len(scene["pairwise_distances_m"]), 1)
        self.assertGreater(scene["pairwise_distances_m"][0]["distance_m"], 0.4)

        # Sort by world X so p_left is left person (larger), p_right is right (smaller).
        people = sorted(scene["people"], key=lambda p: p["world_offset_m"][0])
        p_left, p_right = people[0], people[1]
        self.assertLess(p_left["world_offset_m"][0], 0.0)
        self.assertGreater(p_right["world_offset_m"][0], 0.0)

        # Smaller person in image must be placed farther from camera (larger camera_distance_m,
        # smaller world Z in right-handed +Z-toward-camera frame).
        self.assertGreater(p_right["camera_distance_m"], p_left["camera_distance_m"])
        self.assertLess(p_right["world_offset_m"][2], p_left["world_offset_m"][2])

        # Ground-plane alignment: both people's min Y sits near 0.0m.
        for p in people:
            self.assertAlmostEqual(p["bounds_m"]["min"][1], 0.0, places=3)

    def test_scene_gltf_and_obj_include_neural_surrogate_softbody(self):
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "scene unit-test calibration fixture"
        neural = softbody.NeuralConstitutiveModel.from_dict(raw_model)
        scene = scene3d.reconstruct_scene(self.skels)
        doc = scene3d.to_scene_gltf(
            scene, include_softbody=True, softbody_settle=0.05,
            neural_model=neural,
        )
        self.assertEqual(len(doc["meshes"]), 2)
        for mesh_doc in doc["meshes"]:
            prim = mesh_doc["primitives"][0]
            self.assertEqual(len(prim["targets"]), 1)
            self.assertEqual(mesh_doc["weights"], [1.0])
            self.assertEqual(mesh_doc["extras"]["targetNames"], ["NeuralSurrogateSoftBody"])
        reports = doc["asset"]["extras"]["neural_surrogate_softbody"]
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(
            r["neural_model"]["provenance"] == "scene unit-test calibration fixture"
            for r in reports
        ))
        obj_plain = scene3d.export_scene_obj(scene)
        obj_soft = scene3d.export_scene_obj(scene, include_softbody=True, softbody_settle=0.05)
        self.assertNotEqual(obj_plain, obj_soft)

    def test_scene_fk_rejects_malformed_template(self):
        # The scene3d half of the template pass-through contract:
        # _fk_for picked whichever of j_template / j_shapedirs was
        # present and passed the contents through unchecked, so a
        # partial dict silently mixed the caller's half with the
        # built-in defaults, NaN joints propagated into all 24 FK
        # joints, and a short point list escaped as a bare IndexError.
        # The public entries were only shielded incidentally —
        # reconstruct_scene and export_scene_obj pass the same dict
        # through smpl.fit / mesh.build_mesh first — so the funnel now
        # checks the dict itself, and all three surfaces reject what
        # load_template rejects, with ValueError.
        fit_res = smpl.fit(self.skels[0])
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
            ("long_j_template",
             tpl(j_template=points + [[0.0, 0.0, 0.0]])),
            ("empty_shapedirs", tpl(j_shapedirs=[])),
            ("missing_shapedirs", {"j_template": points}),
            ("missing_j_template", {"j_shapedirs": smpl.J_SHAPEDIRS}),
            ("non_dict_template", "not-a-dict"),
        ]
        scene = scene3d.reconstruct_scene(self.skels)
        for name, t in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    scene3d._fk_for(fit_res, template=t)
                with self.assertRaises(ValueError):
                    scene3d.reconstruct_scene(self.skels, template=t)
                with self.assertRaises(ValueError):
                    scene3d.export_scene_obj(scene, template=t)

        # A valid hand-built template still flows through all three,
        # and _fk_for's result matches the no-template default when
        # the template carries the built-in values.
        good = tpl(name="hand_built")
        fk = scene3d._fk_for(fit_res, template=good)
        self.assertEqual(len(fk["joints"]), smpl.NUM_JOINTS)
        self.assertEqual(fk["joints"], scene3d._fk_for(fit_res)["joints"])
        self.assertEqual(
            scene3d.reconstruct_scene(self.skels, template=good)["person_count"], 2
        )
        self.assertIn(
            "o Person_01", scene3d.export_scene_obj(scene, template=good)
        )

    def test_collision_separation_guard(self):
        # Two identical skeletons at the exact same pixel location must be separated.
        dup = [self.skels[0], self.skels[0]]
        scene = scene3d.reconstruct_scene(dup, min_separation_m=0.6)
        self.assertEqual(scene["person_count"], 2)
        self.assertTrue(all(p["collision_adjusted"] for p in scene["people"]))
        self.assertGreaterEqual(scene["pairwise_distances_m"][0]["distance_m"], 0.59)

    def test_combined_gltf_glb_and_obj_export(self):
        scene = scene3d.reconstruct_scene(self.skels)
        doc = scene3d.to_scene_gltf(scene)
        self.assertEqual(doc["asset"]["version"], "2.0")
        self.assertEqual(doc["asset"]["extras"]["person_count"], 2)
        self.assertEqual(len(doc["skins"]), 2)
        self.assertEqual(len(doc["meshes"]), 2)
        self.assertEqual(len(doc["materials"]), 2)
        self.assertEqual(len(doc["nodes"]), 52)  # 2 * (24 joints + 1 mesh + 1 group root)
        self.assertEqual(len(doc["buffers"]), 1)

        glb = scene3d.export_scene_glb(scene)
        magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))

        obj = scene3d.export_scene_obj(scene)
        self.assertIn("o Person_01", obj)
        self.assertIn("o Person_02", obj)
        self.assertIn("# person_count: 2", obj)

    def test_cli_scene3d(self):
        with tempfile.TemporaryDirectory() as td:
            img_path = os.path.join(td, "group.png")
            with open(img_path, "wb") as f:
                f.write(self.group_png)
            glb_path = os.path.join(td, "scene.glb")
            obj_path = os.path.join(td, "scene.obj")
            json_path = os.path.join(td, "scene.json")

            for argv in (
                ["scene3d", img_path, "--format", "glb", "-o", glb_path],
                ["scene3d", img_path, "--format", "obj", "-o", obj_path],
                ["scene3d", img_path, "--format", "json", "-o", json_path],
            ):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0, msg=err.getvalue())

            self.assertGreater(os.path.getsize(glb_path), 10000)
            with open(obj_path, encoding="utf-8") as f:
                self.assertIn("o Person_02", f.read())
            with open(json_path, encoding="utf-8") as f:
                meta = json.loads(f.read())
            self.assertEqual(meta["person_count"], 2)

    @unittest.skipUnless(_blender_bin() is not None, "Blender is unavailable")
    def test_blender_multi_person_glb_import(self):
        scene = scene3d.reconstruct_scene(self.skels)
        glb = scene3d.export_scene_glb(scene)
        with tempfile.TemporaryDirectory() as td:
            glb_path = os.path.join(td, "scene.glb")
            with open(glb_path, "wb") as f:
                f.write(glb)
            script = os.path.join(td, "check.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy, json, sys\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={glb_path!r})\n"
                    "arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() is not None]\n"
                    "xs = sorted(round(m.matrix_world.translation.x + sum(v.co.x for v in m.data.vertices)/len(m.data.vertices), 3) for m in meshes)\n"
                    "print('SCENE_RESULT:' + json.dumps({'armatures': len(arms), 'bones': [len(a.data.bones) for a in arms], 'meshes': len(meshes), 'mesh_xs': xs}))\n"
                )
            proc = subprocess.run(
                [_blender_bin(), "--background", "--python", script],
                capture_output=True, text=True, check=True, timeout=60,
            )
            line = next(
                l for l in proc.stdout.splitlines() if l.startswith("SCENE_RESULT:")
            )
            res = json.loads(line.split("SCENE_RESULT:", 1)[1])
            self.assertEqual(res["armatures"], 2)
            self.assertEqual(res["bones"], [24, 24])
            self.assertEqual(res["meshes"], 2)


if __name__ == "__main__":
    unittest.main()
