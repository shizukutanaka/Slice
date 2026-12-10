"""Tests for VRM 1.0 (VRMC_vrm) humanoid avatar export, CLI, REST, and Blender 5.3.0 import."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from urllib.parse import quote
from http.server import ThreadingHTTPServer

from slice import bitmap, depth, evaluate, knowledge, pipeline, rest, smpl, softbody, vrm


def _colorized_bmp() -> bitmap.Bitmap:
    bmp, _ = evaluate.draw_case(pose="stand")
    w, h = bmp.width, bmp.height
    bg = bmp.get(0, 0)
    px = bytearray(bmp.data)
    mid_y = int(h * 0.52)
    head_y = int(h * 0.28)
    for y in range(h):
        for x in range(w):
            r, g, b, _ = bmp.get(x, y)
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 30:
                i = (y * w + x) * 4
                if y < head_y:
                    px[i:i + 4] = bytes((232, 196, 168, 255))
                elif y < mid_y:
                    px[i:i + 4] = bytes((210, 65, 65, 255))
                else:
                    px[i:i + 4] = bytes((55, 110, 205, 255))
    return bitmap.Bitmap(w, h, bytes(px))


class _TestHandler(rest.Handler):
    pass


class TestVrm1Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp = _colorized_bmp()
        cls.png = bitmap.encode_png(cls.bmp)
        cls.skel = pipeline.ESTIMATOR.estimate(cls.bmp, "adult")
        cls.d_res = depth.estimate(cls.skel, model="adult")
        cls.fit_res = smpl.fit(cls.skel, depth_result=cls.d_res, model="adult")

        cls.td = tempfile.TemporaryDirectory()
        _TestHandler.store = knowledge.KnowledgeStore(os.path.join(cls.td.name, "store"))
        _TestHandler.token = None
        _TestHandler.metering = None
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.td.cleanup()

    def test_vrm_rejects_malformed_fit(self):
        # to_vrm_gltf copied the caller's fit dict and handed it to
        # the skinned exporter / soft-body simulator unvalidated —
        # a NaN betas propagated into the document, and a non-dict
        # failed in the copy with a bare TypeError. The effective fit
        # (after the rest_pose overwrite) is now checked with
        # smpl.validate_fit_dict: with rest_pose=True the overwritten
        # thetas / transl are not required of the caller, but betas
        # always is; with rest_pose=False everything is checked.
        base = {"betas": [0.0] * 10, "thetas": [0.0] * 72,
                "transl": (0.0, 0.0, 0.0)}

        def var(**kw):
            f = dict(base)
            f.update(kw)
            return f

        posed_cases = [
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
        for name, f in posed_cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    vrm.to_vrm_gltf(f, rest_pose=False)
        # At rest, only the betas / non-dict classes are the caller's
        # to answer for; the pose keys are replaced wholesale.
        for name, f in posed_cases:
            if name in ("nan_betas", "missing_betas", "long_betas",
                        "string_betas", "non_dict"):
                with self.subTest(name=f"rest:{name}"):
                    with self.assertRaises(ValueError):
                        vrm.to_vrm_gltf(f)
        no_pose = {"betas": [0.0] * 10}
        self.assertIn("VRMC_vrm",
                      vrm.to_vrm_gltf(no_pose)["extensionsUsed"])
        self.assertIn("VRMC_vrm",
                      vrm.to_vrm_gltf(base, rest_pose=False)["extensionsUsed"])

    def test_vrm1_extension_schema_and_humanoid_bones(self):
        doc = vrm.to_vrm_gltf(self.fit_res, name="UnitAvatar", author="Tester")
        self.assertIn("VRMC_vrm", doc["extensionsUsed"])
        ext = doc["extensions"]["VRMC_vrm"]
        self.assertEqual(ext["specVersion"], "1.0")
        self.assertEqual(ext["meta"]["name"], "UnitAvatar")
        self.assertEqual(ext["meta"]["authors"], ["Tester"])
        self.assertEqual(doc["asset"]["extras"]["state"], "predicted")
        self.assertEqual(doc["asset"]["extras"]["schema"], "slice.vrm/1.0")

        hb = ext["humanoid"]["humanBones"]
        skin_joints = set(doc["skins"][0]["joints"])
        for req in vrm.VRM1_REQUIRED_BONES:
            self.assertIn(req, hb, f"missing required VRM 1.0 bone: {req}")
            self.assertIn(hb[req]["node"], skin_joints)
        self.assertEqual(len(hb), len(vrm.SMPL_TO_VRM1_BONES))
        self.assertIn("neutral", ext["expressions"]["preset"])
        self.assertEqual(len(ext["firstPerson"]["meshAnnotations"]), 1)

    def test_vrm_can_carry_neural_surrogate_softbody_morph_target(self):
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "vrm unit-test calibration fixture"
        neural = softbody.NeuralConstitutiveModel.from_dict(raw_model)
        doc = vrm.to_vrm_gltf(
            self.fit_res, include_softbody=True, softbody_settle=0.05,
            neural_model=neural,
        )
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(len(prim["targets"]), 6)
        self.assertEqual(doc["meshes"][0]["weights"][-1], 1.0)
        self.assertEqual(doc["meshes"][0]["extras"]["targetNames"][-1], "NeuralSurrogateSoftBody")
        self.assertEqual(
            doc["asset"]["extras"]["neural_surrogate_softbody"]["schema"],
            "slice.softbody/1.0",
        )
        self.assertEqual(
            doc["asset"]["extras"]["neural_surrogate_softbody"]["neural_model"]["provenance"],
            "vrm unit-test calibration fixture",
        )

    def test_export_vrm_from_image_and_rest_and_cli(self):
        blob = vrm.export_vrm_from_image(
            self.bmp, self.skel, self.fit_res, depth_result=self.d_res,
            texture_size=128, name="ImgAvatar",
        )
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual((magic, version, total_len), (b"glTF", 2, len(blob)))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        gdoc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(gdoc["extensions"]["VRMC_vrm"]["specVersion"], "1.0")
        self.assertEqual(len(gdoc["images"]), 1)
        self.assertEqual(len(gdoc["meshes"][0]["primitives"][0]["targets"]), 5)

        # REST POST /vrm with an external constitutive model supplied as URL-encoded JSON.
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "vrm REST calibration fixture"
        neural_q = quote(json.dumps(raw_model, separators=(",", ":")), safe="")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/vrm?texture=1&texture_size=128&morph_targets=1&name=WebAvatar&softbody=1&neural_model={neural_q}",
            data=self.png, method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("slice_avatar.vrm", resp.headers.get("Content-Disposition", ""))
            rblob = resp.read()
        self.assertEqual(rblob[:4], b"glTF")
        chunk_len_r, chunk_type_r = struct.unpack_from("<I4s", rblob, 12)
        self.assertEqual(chunk_type_r, b"JSON")
        rdoc = json.loads(rblob[20:20 + chunk_len_r].decode("utf-8"))
        self.assertEqual(rdoc["meshes"][0]["extras"]["targetNames"][-1], "NeuralSurrogateSoftBody")
        self.assertEqual(rdoc["meshes"][0]["weights"][-1], 1.0)
        self.assertEqual(
            rdoc["asset"]["extras"]["neural_surrogate_softbody"]["neural_model"]["provenance"],
            "vrm REST calibration fixture",
        )

        # Viewer button check
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=10) as resp:
            self.assertIn("dlVrm", resp.read().decode("utf-8"))

        # CLI slice vrm
        with tempfile.TemporaryDirectory() as td:
            img_path = os.path.join(td, "fig.png")
            out_vrm = os.path.join(td, "avatar.vrm")
            with open(img_path, "wb") as f:
                f.write(self.png)
            res = subprocess.run(
                [sys.executable, "-m", "slice", "vrm", img_path,
                 "--texture-size", "128", "--name", "CliAvatar", "--softbody", "-o", out_vrm],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(out_vrm, "rb") as f:
                cblob = f.read()
            self.assertEqual(cblob[:4], b"glTF")

    def test_blender_imports_vrm_container(self):
        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")

        blob = vrm.export_vrm_from_image(
            self.bmp, self.skel, self.fit_res, depth_result=self.d_res,
            texture_size=256, name="BlenderVrmAvatar",
        )
        with tempfile.TemporaryDirectory() as td:
            # Blender's built-in glTF importer accepts VRM 1.0 GLB containers (.glb extension)
            vrm_glb = os.path.join(td, "avatar_vrm.glb")
            with open(vrm_glb, "wb") as f:
                f.write(blob)
            script = os.path.join(td, "check_vrm.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={vrm_glb!r})\n"
                    "arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']\n"
                    "assert len(arms) == 1 and len(arms[0].data.bones) == 24, f'unexpected armatures: {len(arms)}'\n"
                    "meshes = [o for o in bpy.data.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]\n"
                    "assert len(meshes) == 1\n"
                    "m = meshes[0]\n"
                    "assert len(m.data.uv_layers) >= 1\n"
                    "assert m.data.shape_keys is not None and len(m.data.shape_keys.key_blocks) >= 6\n"
                    "imgs = [img for img in bpy.data.images if img.size[0] == 256 and img.size[1] == 256]\n"
                    "assert len(imgs) >= 1\n"
                    "print('BLENDER_VRM1_OK')\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_VRM1_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
