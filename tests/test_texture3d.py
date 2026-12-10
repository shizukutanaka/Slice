"""Tests for UV coordinates, SMPL-beta morph targets (Shape Keys), and photo texture baking."""

import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

from slice import bitmap, depth, evaluate, mesh, pipeline, smpl, texture3d


def _colorized_figure_bmp() -> bitmap.Bitmap:
    """Create a synthetic figure with distinct colored upper shirt (red) and lower pants (blue)."""
    bmp, _ = evaluate.draw_case(pose="stand")
    w, h = bmp.width, bmp.height
    bg = bmp.get(0, 0)
    px = bytearray(bmp.data)
    mid_y = int(h * 0.52)
    head_y = int(h * 0.28)
    for y in range(h):
        for x in range(w):
            r, g, b, a = bmp.get(x, y)
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 30:
                i = (y * w + x) * 4
                if y < head_y:
                    px[i:i + 4] = bytes((232, 196, 168, 255))  # skin tone head
                elif y < mid_y:
                    px[i:i + 4] = bytes((210, 65, 65, 255))   # red shirt
                else:
                    px[i:i + 4] = bytes((55, 110, 205, 255))  # blue pants
    return bitmap.Bitmap(w, h, bytes(px))


class TestTextureAndMorphTargets3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp = _colorized_figure_bmp()
        cls.skel = pipeline.ESTIMATOR.estimate(cls.bmp, "adult")
        cls.d_res = depth.estimate(cls.skel, model="adult")
        cls.fit_res = smpl.fit(cls.skel, depth_result=cls.d_res, model="adult")

    def test_uvs_and_morph_targets_in_gltf(self):
        doc = mesh.to_skinned_gltf(self.fit_res, include_morph_targets=True)
        prim = doc["meshes"][0]["primitives"][0]
        self.assertIn("TEXCOORD_0", prim["attributes"])
        self.assertIn("targets", prim)
        self.assertEqual(len(prim["targets"]), len(mesh.MORPH_TARGET_SPECS))
        self.assertEqual(
            doc["meshes"][0]["extras"]["targetNames"],
            [spec[0] for spec in mesh.MORPH_TARGET_SPECS],
        )
        # Verify each morph target accessor has non-zero displacement range.
        for tgt in prim["targets"]:
            acc = doc["accessors"][tgt["POSITION"]]
            self.assertEqual(acc["type"], "VEC3")
            span = sum(abs(mx - mn) for mn, mx in zip(acc["min"], acc["max"]))
            self.assertGreater(span, 0.01)

    def test_bake_texture_preserves_subject_colors(self):
        tex = texture3d.bake_texture_from_image(
            self.bmp, self.skel, self.fit_res, depth_result=self.d_res, size=128
        )
        self.assertEqual(tex["schema"], "slice.texture3d/1.0")
        self.assertEqual(tex["state"], "predicted")
        self.assertEqual(tex["width"], 128)
        self.assertEqual(tex["height"], 128)
        self.assertGreater(tex["observed_texel_ratio"], 0.25)
        self.assertTrue(tex["png_bytes"].startswith(b"\x89PNG\r\n\x1a\n"))

        # Decoded texture should contain both reddish upper-body and bluish lower-body texels.
        decoded = bitmap.decode(tex["png_bytes"])
        red_px = 0
        blue_px = 0
        for y in range(decoded.height):
            for x in range(decoded.width):
                r, g, b, _ = decoded.get(x, y)
                if r > 150 and r > b + 50:
                    red_px += 1
                if b > 140 and b > r + 50:
                    blue_px += 1
        self.assertGreater(red_px, 50)
        self.assertGreater(blue_px, 50)

    def test_bake_texture_rejects_malformed_template(self):
        # The texture3d half of the template pass-through contract:
        # bake_texture_from_image read template["j_template"] /
        # ["j_shapedirs"] directly, before mesh.build_mesh — the
        # incidental downstream check — ever ran, so a missing key
        # escaped as a bare KeyError and a non-dict template as a
        # TypeError, while the content classes were only rejected
        # because build_mesh happened to run downstream. The entry now
        # checks the dict first, so it rejects what load_template
        # rejects, with ValueError.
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
        for name, t in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    texture3d.bake_texture_from_image(
                        self.bmp, self.skel, self.fit_res,
                        depth_result=self.d_res, size=64, template=t,
                    )
                with self.assertRaises(ValueError):
                    texture3d.export_textured_glb(
                        self.bmp, self.skel, self.fit_res,
                        depth_result=self.d_res, size=64, template=t,
                    )

        # A valid hand-built template still bakes.
        good = tpl(name="hand_built")
        tex = texture3d.bake_texture_from_image(
            self.bmp, self.skel, self.fit_res,
            depth_result=self.d_res, size=64, template=good,
        )
        self.assertEqual(tex["width"], 64)
        self.assertTrue(tex["png_bytes"].startswith(b"\x89PNG\r\n\x1a\n"))

    def test_bake_texture_rejects_malformed_fit(self):
        # The fit-dict sibling of the template guard above:
        # bake_texture_from_image read smpl_fit["betas"] /
        # ["thetas"] / ["transl"] directly, so a missing key escaped
        # as a bare KeyError, a short transl as a bare IndexError,
        # and a NaN coefficient surfaced as an unrelated conversion
        # error deep in the bake. The entry now checks the dict with
        # smpl.validate_fit_dict first.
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
            ("missing_thetas",
             {k: v for k, v in base.items() if k != "thetas"}),
            ("short_transl", var(transl=[0.0, 0.0])),
            ("long_betas", var(betas=[0.0] * 11)),
            ("string_betas", var(betas="1234567890")),
            ("non_dict", [1, 2, 3]),
        ]
        for name, f in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    texture3d.bake_texture_from_image(
                        self.bmp, self.skel, f,
                        depth_result=self.d_res, size=64,
                    )

        # A valid hand-built fit still bakes.
        tex = texture3d.bake_texture_from_image(
            self.bmp, self.skel, base, depth_result=self.d_res, size=64,
        )
        self.assertEqual(tex["width"], 64)

    def test_export_textured_glb_structure(self):
        blob = texture3d.export_textured_glb(
            self.bmp,
            self.skel,
            self.fit_res,
            depth_result=self.d_res,
            size=128,
            include_morph_targets=True,
        )
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(blob))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        doc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(len(doc["images"]), 1)
        self.assertEqual(len(doc["textures"]), 1)
        self.assertIn("baseColorTexture", doc["materials"][0]["pbrMetallicRoughness"])
        self.assertEqual(len(doc["meshes"][0]["primitives"][0]["targets"]), 5)

    def test_blender_textured_morph_glb_import(self):
        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")

        blob = texture3d.export_textured_glb(
            self.bmp,
            self.skel,
            self.fit_res,
            depth_result=self.d_res,
            size=256,
            include_morph_targets=True,
        )
        with tempfile.TemporaryDirectory() as td:
            glb_path = os.path.join(td, "textured_morph.glb")
            with open(glb_path, "wb") as f:
                f.write(blob)

            script = os.path.join(td, "check.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy, json\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={glb_path!r})\n"
                    "meshes = [o for o in bpy.data.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]\n"
                    "assert len(meshes) == 1, f'expected 1 skinned mesh, got {len(meshes)}'\n"
                    "m = meshes[0]\n"
                    "assert len(m.data.uv_layers) >= 1, 'no UV layer imported'\n"
                    "assert m.data.shape_keys is not None, 'no shape keys imported'\n"
                    "kb = m.data.shape_keys.key_blocks\n"
                    "names = [k.name for k in kb]\n"
                    "for req in ('Height', 'Weight', 'ShoulderWidth', 'HipWidth', 'LimbLength'):\n"
                    "    assert req in names, f'missing shape key {req} in {names}'\n"
                    "imgs = [img for img in bpy.data.images if img.size[0] == 256 and img.size[1] == 256]\n"
                    "assert len(imgs) >= 1, f'expected 256x256 embedded image, got {[(i.name, list(i.size)) for i in bpy.data.images]}'\n"
                    "dg = bpy.context.evaluated_depsgraph_get()\n"
                    "base_x = max(v.co.x for v in m.evaluated_get(dg).to_mesh().vertices) - min(v.co.x for v in m.evaluated_get(dg).to_mesh().vertices)\n"
                    "kb['Weight'].value = 1.0\n"
                    "bpy.context.view_layer.update()\n"
                    "dg2 = bpy.context.evaluated_depsgraph_get()\n"
                    "wide_x = max(v.co.x for v in m.evaluated_get(dg2).to_mesh().vertices) - min(v.co.x for v in m.evaluated_get(dg2).to_mesh().vertices)\n"
                    "print('BLENDER_TEX_MORPH_OK', json.dumps({'uv_layers': len(m.data.uv_layers), 'shape_keys': names, 'base_x': round(base_x, 4), 'wide_x': round(wide_x, 4)}))\n"
                    "assert abs(wide_x - base_x) > 0.005, f'Weight shape key did not deform mesh ({base_x} vs {wide_x})'\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_TEX_MORPH_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
