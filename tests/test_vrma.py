"""Tests for VRM Animation 1.0 (VRMC_vrm_animation / .vrma) export, CLI, REST, and Blender 5.3.0."""

import base64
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
from http.server import ThreadingHTTPServer

from slice import anim3d, bitmap, evaluate, knowledge, pipeline, rest, smpl, vrm, vrma


class _TestHandler(rest.Handler):
    pass


class TestVrma1Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmps = [evaluate.draw_case(pose=p)[0] for p in ("stand", "walk", "tpose")]
        cls.pngs = [bitmap.encode_png(b) for b in cls.bmps]
        cls.skels = [pipeline.ESTIMATOR.estimate(b, "adult") for b in cls.bmps]
        cls.clip = anim3d.fit_sequence(cls.skels, fps=12.0, smooth_window=3, lock_feet=True)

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

    def test_vrma1_schema_bones_and_channels(self):
        doc = vrma.to_vrma_gltf(self.clip, name="WalkClip")
        self.assertIn("VRMC_vrm_animation", doc["extensionsUsed"])
        ext = doc["extensions"]["VRMC_vrm_animation"]
        self.assertEqual(ext["specVersion"], "1.0")
        hb = ext["humanoid"]["humanBones"]
        for req in vrm.VRM1_REQUIRED_BONES:
            self.assertIn(req, hb)
        self.assertEqual(len(hb), len(vrm.SMPL_TO_VRM1_BONES))
        self.assertEqual(doc["asset"]["extras"]["schema"], "slice.vrma/1.0")
        self.assertEqual(doc["asset"]["extras"]["state"], "predicted")
        self.assertTrue(doc["asset"]["extras"]["foot_locked"])

        anim = doc["animations"][0]
        self.assertEqual(anim["name"], "WalkClip")
        # 1 hips translation + 22 bone rotations
        self.assertEqual(len(anim["channels"]), 1 + len(vrm.SMPL_TO_VRM1_BONES))
        self.assertEqual(anim["channels"][0]["target"], {"node": 0, "path": "translation"})

    def test_vrma_rejects_malformed_template(self):
        # The VRMA half of the template pass-through contract:
        # to_vrma_gltf read template["j_template"] / ["j_shapedirs"]
        # directly and never passed through any check, so a malformed
        # dict corrupted the export silently — a NaN or infinite joint
        # landed in the node translations and in the GLB JSON chunk as
        # a bare NaN/Infinity token (invalid JSON), a 25th joint point
        # and a 4-component point were silently dropped, an empty
        # j_shapedirs silently disabled shape variation, and a bool was
        # silently read as 0/1 — while a beyond-float32 value only
        # exploded as an OverflowError deep in the float packing and
        # missing keys were a bare KeyError. The entry point now
        # rejects the classes load_template rejects, with ValueError.
        points = [list(p) for p in smpl.J_TEMPLATE]

        def tpl(**over):
            t = {"j_template": points, "j_shapedirs": smpl.J_SHAPEDIRS}
            t.update(over)
            return t

        cases = [
            ("nan_j_template",
             tpl(j_template=[[float("nan"), 0.0, 0.0]] + points[1:])),
            ("inf_j_template",
             tpl(j_template=[[float("inf"), 0.0, 0.0]] + points[1:])),
            ("beyond_float32",
             tpl(j_template=[[1e300, 0.0, 0.0]] + points[1:])),
            ("short_j_template", tpl(j_template=points[:-1])),
            ("long_j_template",
             tpl(j_template=points + [[0.0, 0.0, 0.0]])),
            ("long_point",
             tpl(j_template=[[0.0, 0.0, 0.0, 0.0]] + points[1:])),
            ("bool_point",
             tpl(j_template=[[True, 0.0, 0.0]] + points[1:])),
            ("empty_shapedirs", tpl(j_shapedirs=[])),
            ("short_shapedirs_basis",
             tpl(j_shapedirs=[smpl.J_SHAPEDIRS[0][:-1]])),
            ("missing_shapedirs", {"j_template": points}),
            ("missing_j_template", {"j_shapedirs": smpl.J_SHAPEDIRS}),
            ("non_dict_template", "not-a-dict"),
        ]
        for name, t in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    vrma.to_vrma_gltf(self.clip, template=t)
                with self.assertRaises(ValueError):
                    vrma.export_vrma_bytes(self.clip, template=t)

        # A valid hand-built template still flows through, and the
        # built-in defaults wrapped as a dict give the default nodes.
        good = tpl(name="hand_built")
        doc = vrma.to_vrma_gltf(self.clip, template=good)
        self.assertEqual(len(doc["nodes"]), len(vrm.SMPL_TO_VRM1_BONES))
        default_tpl = {"j_template": smpl.J_TEMPLATE,
                       "j_shapedirs": smpl.J_SHAPEDIRS}
        self.assertEqual(
            vrma.to_vrma_gltf(self.clip, template=default_tpl)["nodes"],
            vrma.to_vrma_gltf(self.clip)["nodes"],
        )

    def test_vrma_binary_rest_cli_and_viewer(self):
        blob = vrma.export_vrma_bytes(self.clip, name="BinWalk")
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual((magic, version, total_len), (b"glTF", 2, len(blob)))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        gdoc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(gdoc["extensions"]["VRMC_vrm_animation"]["specVersion"], "1.0")

        # REST POST /vrma and POST /anim3d?format=vrma
        payload = json.dumps({
            "frames": [base64.b64encode(p).decode("ascii") for p in self.pngs[:2]],
            "fps": 12,
            "smooth": 3,
        }).encode("utf-8")
        for path in ("/vrma?lock_feet=1", "/anim3d?format=vrma&lock_feet=1"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}{path}",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("slice_motion.vrma", resp.headers.get("Content-Disposition", ""))
                rblob = resp.read()
            self.assertEqual(rblob[:4], b"glTF")

        # Viewer button check
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=10) as resp:
            self.assertIn("dlAnimVrma", resp.read().decode("utf-8"))

        # CLI slice anim3d --format vrma
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "f1.png")
            f2 = os.path.join(td, "f2.png")
            out_vrma = os.path.join(td, "motion.vrma")
            with open(f1, "wb") as f:
                f.write(self.pngs[0])
            with open(f2, "wb") as f:
                f.write(self.pngs[1])
            res = subprocess.run(
                [sys.executable, "-m", "slice", "anim3d", f1, f2,
                 "--format", "vrma", "--fps", "12", "--lock-feet", "-o", out_vrma],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(out_vrma, "rb") as f:
                cblob = f.read()
            self.assertEqual(cblob[:4], b"glTF")

    def test_blender_imports_vrma_container(self):
        blender = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
        if not os.path.exists(blender):
            self.skipTest("Blender not installed")

        blob = vrma.export_vrma_bytes(self.clip, name="BlenderVrma")
        with tempfile.TemporaryDirectory() as td:
            vrma_glb = os.path.join(td, "motion_vrma.glb")
            with open(vrma_glb, "wb") as f:
                f.write(blob)
            script = os.path.join(td, "check_vrma.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(
                    "import bpy\n"
                    "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                    f"bpy.ops.import_scene.gltf(filepath={vrma_glb!r})\n"
                    "names = {o.name for o in bpy.data.objects}\n"
                    "for req in ('hips', 'spine', 'head', 'leftUpperArm', 'rightFoot'):\n"
                    "    assert req in names, f'missing VRMA bone node {req} in {names}'\n"
                    "assert len(bpy.data.actions) >= 1, 'no animation actions imported'\n"
                    "print('BLENDER_VRMA1_OK', len(bpy.data.objects), len(bpy.data.actions))\n"
                )
            res = subprocess.run(
                [blender, "--background", "--python", script],
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)
            self.assertIn("BLENDER_VRMA1_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
