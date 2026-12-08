"""Tests for multi-frame 3D animation (/anim3d) and Unity ZIP (/unity) REST endpoints."""

from __future__ import annotations

import base64
import io
import json
import struct
import tempfile
import threading
import unittest
import zipfile
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from slice import bitmap, evaluate, knowledge, rest, softbody


class _TestAnimHandler(rest.Handler):
    pass


class TestRestAnim3DAndUnity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        _TestAnimHandler.store = knowledge.KnowledgeStore(cls._tmpdir.name)
        _TestAnimHandler.token = None
        _TestAnimHandler.metering = None
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _TestAnimHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

        f1, _ = evaluate.draw_case(pose="stand")
        f2, _ = evaluate.draw_case(pose="arms_up")
        f3, _ = evaluate.draw_case(pose="stand")
        cls.pngs = [bitmap.encode_png(b) for b in (f1, f2, f3)]
        cls.seq_payload = json.dumps({
            "frames": [base64.b64encode(p).decode("ascii") for p in cls.pngs],
            "fps": 12,
            "smooth": 3,
        }).encode("utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls._tmpdir.cleanup()

    def setUp(self):
        _TestAnimHandler.token = None

    def _post(self, path: str, body: bytes, ctype: str = "application/json",
              token: str | None = None):
        headers = {"Content-Type": ctype}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()

    def test_anim3d_json_preview(self):
        code, _, raw = self._post("/anim3d?format=json", self.seq_payload)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["schema"], "slice.anim3d.preview/1.0")
        self.assertEqual(doc["state"], "predicted")
        self.assertEqual(doc["frame_count"], 3)
        self.assertEqual(doc["fps"], 12.0)
        self.assertEqual(len(doc["frames"]), 3)
        self.assertGreater(len(doc["faces"]), 100)
        for fr in doc["frames"]:
            self.assertEqual(len(fr["joints_3d"]), 24)
            self.assertGreater(len(fr["vertices"]), 100)

    def test_anim3d_softbody_json_and_gltf(self):
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "anim3d REST calibration fixture"
        neural_q = quote(json.dumps(raw_model, separators=(",", ":")), safe="")
        code, _, raw = self._post(
            f"/anim3d?format=json&softbody=1&softbody_substeps=1&neural_model={neural_q}",
            self.seq_payload,
        )
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["softbody"]["schema"], "slice.softbody.anim/1.0")
        self.assertGreater(doc["softbody"]["diagnostics"]["max_displacement_m"], 0.0)
        self.assertEqual(
            doc["softbody"]["neural_model"]["provenance"],
            "anim3d REST calibration fixture",
        )

        code, _, gltf = self._post(
            "/anim3d?format=gltf&softbody=1&softbody_substeps=1", self.seq_payload
        )
        self.assertEqual(code, 200)
        gdoc = json.loads(gltf.decode("utf-8"))
        prim = gdoc["meshes"][0]["primitives"][0]
        self.assertEqual(len(prim["targets"]), doc["frame_count"])
        self.assertTrue(any(
            ch["target"]["path"] == "weights"
            for ch in gdoc["animations"][0]["channels"]
        ))

    def test_anim3d_glb_gltf_and_bvh(self):
        code, hdrs, glb = self._post("/anim3d?format=glb", self.seq_payload)
        self.assertEqual(code, 200)
        self.assertIn("model/gltf-binary", hdrs.get("Content-Type", ""))
        magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))

        code, hdrs, gltf = self._post("/anim3d?format=gltf", self.seq_payload)
        self.assertEqual(code, 200)
        self.assertIn("model/gltf+json", hdrs.get("Content-Type", ""))
        gdoc = json.loads(gltf.decode("utf-8"))
        self.assertEqual(len(gdoc["animations"]), 1)
        self.assertEqual(len(gdoc["animations"][0]["channels"]), 25)

        code, _, bvh = self._post("/anim3d?format=bvh", self.seq_payload)
        self.assertEqual(code, 200)
        text = bvh.decode("utf-8")
        self.assertIn("HIERARCHY", text)
        self.assertIn("Frames: 3", text)

    def test_unity_static_and_animated_zip(self):
        # Single static image -> Unity ZIP, with a custom constitutive model query.
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "unity REST calibration fixture"
        neural_q = quote(json.dumps(raw_model, separators=(",", ":")), safe="")
        code, hdrs, zbytes = self._post(
            f"/unity?softbody=1&neural_model={neural_q}",
            self.pngs[0], ctype="application/octet-stream",
        )
        self.assertEqual(code, 200)
        self.assertIn("application/zip", hdrs.get("Content-Type", ""))
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            names = set(zf.namelist())
            self.assertIn("figure_skinned.glb", names)
            self.assertIn("figure_skinned.obj", names)
            self.assertIn("slice_humanoid.json", names)
            self.assertIn("Editor/SliceHumanoidPostprocessor.cs", names)
            self.assertIn("README_UNITY.md", names)
            self.assertIn("neural_surrogate_softbody.json", names)
            hjson = json.loads(zf.read("slice_humanoid.json").decode("utf-8"))
            self.assertFalse(hjson["unity_editor_verified"])
            sbjson = json.loads(zf.read("neural_surrogate_softbody.json").decode("utf-8"))
            self.assertEqual(
                sbjson["neural_model"]["provenance"],
                "unity REST calibration fixture",
            )

        # Multi-frame sequence -> animated Unity ZIP with 3D BVH
        code, _, zbytes2 = self._post("/unity", self.seq_payload)
        self.assertEqual(code, 200)
        with zipfile.ZipFile(io.BytesIO(zbytes2)) as zf:
            names2 = set(zf.namelist())
            self.assertIn("figure_skinned.glb", names2)
            self.assertIn("figure_3d.bvh", names2)
            self.assertIn("Editor/SliceHumanoidPostprocessor.cs", names2)

    def test_anim3d_errors_and_auth(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/anim3d?format=mp4", self.seq_payload)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/anim3d?format=gltf&softbody=1&softbody_basis=129", self.seq_payload)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/anim3d?format=json", b"not-json")
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/anim3d?format=json", json.dumps({"frames": []}).encode())
        self.assertEqual(ctx.exception.code, 400)

        _TestAnimHandler.token = "tok-anim"
        with self.assertRaises(HTTPError) as ctx:
            self._post("/unity", self.pngs[0], ctype="application/octet-stream")
        self.assertEqual(ctx.exception.code, 401)

        code, _, _ = self._post(
            "/unity", self.pngs[0], ctype="application/octet-stream", token="tok-anim"
        )
        self.assertEqual(code, 200)


if __name__ == "__main__":
    unittest.main()
