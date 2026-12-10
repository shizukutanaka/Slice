"""Tests for OpenUSD (.usda / 64-byte-aligned .usdz) UsdSkel + PBR texture export and Blender 5.3.0 import."""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from slice import anim3d, evaluate, pipeline, smpl, texture3d, usd


class TestOpenUsdExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmps = [evaluate.draw_case(pose=p)[0] for p in ("stand", "walk", "tpose")]
        cls.skels = [pipeline.ESTIMATOR.estimate(b, "adult") for b in cls.bmps]
        cls.fit = smpl.fit(cls.skels[0])
        cls.tex_png = texture3d.bake_texture_from_image(
            cls.bmps[0], cls.skels[0], cls.fit, size=128
        )["png_bytes"]
        cls.clip = anim3d.fit_sequence(cls.skels, fps=12.0, smooth_window=3, lock_feet=True)

    def test_static_usda_and_aligned_usdz_with_texture(self):
        usda_text = usd.export_usda(self.fit, name="TestAvatar", texture_asset="texture.png")
        self.assertTrue(usda_text.startswith("#usda 1.0"))
        self.assertIn('defaultPrim = "TestAvatar"', usda_text)
        self.assertIn('string schema = "slice.usd/1.0"', usda_text)
        self.assertIn('string state = "predicted"', usda_text)
        self.assertIn('def SkelRoot "TestAvatar"', usda_text)
        self.assertIn('def Skeleton "Skeleton"', usda_text)
        self.assertIn("pelvis/spine1/spine2/spine3/neck/head", usda_text)
        self.assertIn('uniform token info:id = "UsdUVTexture"', usda_text)
        self.assertIn("asset inputs:file = @texture.png@", usda_text)

        usdz_blob = usd.export_usdz(self.fit, name="TestAvatar", texture_png=self.tex_png)
        self.assertTrue(usd.verify_usdz_alignment(usdz_blob))
        with zipfile.ZipFile(io.BytesIO(usdz_blob), "r") as zf:
            names = zf.namelist()
            self.assertEqual(names, ["TestAvatar.usda", "texture.png"])
            for info in zf.infolist():
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
            self.assertEqual(zf.read("texture.png"), self.tex_png)

    def test_animated_usda_and_usdz(self):
        usda_text = usd.export_animated_usda(self.clip, name="WalkAnim")
        self.assertIn("startTimeCode = 0", usda_text)
        self.assertIn("endTimeCode = 2", usda_text)
        self.assertIn("timeCodesPerSecond = 12", usda_text)
        self.assertIn("bool footLocked = true", usda_text)
        self.assertIn("float3[] translations.timeSamples = {", usda_text)
        self.assertIn("quatf[] rotations.timeSamples = {", usda_text)

        usdz_blob = usd.export_animated_usdz(self.clip, name="WalkAnim", texture_png=self.tex_png)
        self.assertTrue(usd.verify_usdz_alignment(usdz_blob))
        with zipfile.ZipFile(io.BytesIO(usdz_blob), "r") as zf:
            self.assertEqual(zf.namelist(), ["WalkAnim.usda", "texture.png"])

        with self.assertRaises(ValueError):
            usd.export_animated_usda({"frames": []})

    def test_usd_exporters_reject_malformed_template(self):
        # The USD half of the template pass-through contract: the
        # exporters read template["j_template"] / ["j_shapedirs"]
        # directly to compute the skeleton's rest joints. Before this
        # guard most malformed classes were only rejected incidentally,
        # downstream inside mesh.build_mesh, and several escaped as a
        # bare KeyError (missing keys), a TypeError (a non-dict
        # template), or an IndexError (a short j_template, hit by
        # rest_joints before build_mesh ever ran). The shared document
        # builder now checks the dict at the funnel, so all four
        # exporters reject what load_template rejects, with ValueError.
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
                    usd.export_usda(self.fit, template=t)
                with self.assertRaises(ValueError):
                    usd.export_usdz(self.fit, template=t)
                with self.assertRaises(ValueError):
                    usd.export_animated_usda(self.clip, template=t)
                with self.assertRaises(ValueError):
                    usd.export_animated_usdz(self.clip, template=t)

        # A valid hand-built template still flows through all four.
        good = tpl(name="hand_built")
        self.assertTrue(
            usd.export_usda(self.fit, template=good).startswith("#usda 1.0")
        )
        self.assertTrue(usd.verify_usdz_alignment(
            usd.export_usdz(self.fit, template=good)
        ))
        self.assertTrue(
            usd.export_animated_usda(self.clip, template=good)
            .startswith("#usda 1.0")
        )
        self.assertTrue(usd.verify_usdz_alignment(
            usd.export_animated_usdz(self.clip, template=good)
        ))

    def test_export_usda_rejects_malformed_fit_values(self):
        # export_usda deliberately defaults missing fit keys to the
        # neutral fit, but it applied no check to values that were
        # present: a NaN coefficient landed in the document text as
        # `nan`, a string betas was silently reinterpreted digit by
        # digit, a short thetas escaped as a bare IndexError, and a
        # non-dict fit as a bare AttributeError. The effective dict
        # (after the defaults) is now checked with
        # smpl.validate_fit_dict, so present-but-malformed values are
        # rejected while the missing-key defaults are unchanged.
        base = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
                "transl": (0.0, 0.0, 0.0)}

        def var(**kw):
            f = dict(base)
            f.update(kw)
            return f

        cases = [
            ("nan_betas", var(betas=[float("nan")] + [0.0] * 9)),
            ("nan_thetas", var(thetas=[float("nan")] + [0.0] * 71)),
            ("short_thetas", var(thetas=[0.0] * 71)),
            ("short_transl", var(transl=[0.0, 0.0])),
            ("long_betas", var(betas=[0.0] * 11)),
            ("bool_betas", var(betas=[True] + [0.0] * 9)),
            ("string_betas", var(betas="1234567890")),
            ("non_dict", [1, 2, 3]),
        ]
        for name, f in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    usd.export_usda(f)
                with self.assertRaises(ValueError):
                    usd.export_usdz(f)

        # Missing keys still fall back to the neutral fit, and a
        # valid fit still exports.
        self.assertTrue(usd.export_usda({}).startswith("#usda 1.0"))
        self.assertTrue(usd.export_usda(base).startswith("#usda 1.0"))

    def test_blender_native_usd_import_static_and_animated_usdz(self):
        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")

        static_usdz = usd.export_usdz(self.fit, name="BlenderStatic", texture_png=self.tex_png)
        anim_usdz = usd.export_animated_usdz(self.clip, name="BlenderAnim", texture_png=self.tex_png)
        with tempfile.TemporaryDirectory() as td:
            p_static = os.path.join(td, "static.usdz")
            p_anim = os.path.join(td, "anim.usdz")
            with open(p_static, "wb") as f:
                f.write(static_usdz)
            with open(p_anim, "wb") as f:
                f.write(anim_usdz)
            script = os.path.join(td, "check_usd.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.wm.usd_import(filepath={p_static!r})\n"
                    "arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "meshes = [o for o in bpy.data.objects if o.type == 'MESH']\n"
                    "assert len(arms) == 1, f'expected 1 static armature, got {len(arms)}'\n"
                    "assert len(arms[0].data.bones) == 24, f'expected 24 bones, got {len(arms[0].data.bones)}'\n"
                    "assert len(meshes) == 1 and len(meshes[0].data.vertices) > 200\n"
                    "assert len(meshes[0].data.uv_layers) >= 1, 'missing UV layer'\n"
                    "assert len(bpy.data.images) >= 1, 'missing embedded USDZ texture image'\n"
                    "\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.wm.usd_import(filepath={p_anim!r})\n"
                    "arms2 = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "assert len(arms2) == 1 and len(arms2[0].data.bones) == 24\n"
                    "assert len(bpy.data.actions) >= 1, 'no SkelAnimation action imported'\n"
                    "print('BLENDER_OPENUSD_OK', len(arms2[0].data.bones), len(bpy.data.actions))\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_OPENUSD_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
