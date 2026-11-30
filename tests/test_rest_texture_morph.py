"""Tests for CLI/REST/Viewer integration of photo UV texture baking and SMPL-beta morph targets."""

import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

from http.server import ThreadingHTTPServer
from slice import bitmap, evaluate, knowledge, rest


class _TestHandler(rest.Handler):
    pass


def _colorized_png_bytes() -> bytes:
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
    return bitmap.encode_png(bitmap.Bitmap(w, h, bytes(px)))


class TestRestCliTextureMorph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        _TestHandler.store = knowledge.KnowledgeStore(os.path.join(cls.td.name, "store"))
        _TestHandler.token = None
        _TestHandler.metering = None
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.png = _colorized_png_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.td.cleanup()

    def _post(self, path: str, body: bytes) -> tuple[int, str, bytes]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    def test_rest_mesh_json_with_texture_and_morph_targets(self):
        status, _, raw = self._post(
            "/mesh?format=json&texture=1&morph_targets=1&texture_size=128",
            self.png,
        )
        self.assertEqual(status, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["state"], "predicted")
        self.assertEqual(len(doc["morph_targets"]), 5)
        self.assertEqual(
            [t["name"] for t in doc["morph_targets"]],
            ["Height", "Weight", "ShoulderWidth", "HipWidth", "LimbLength"],
        )
        self.assertEqual(len(doc["vertex_colors"]), len(doc["vertices"]))
        self.assertGreater(doc["observed_texel_ratio"], 0.25)

    def test_rest_mesh_glb_with_texture_and_morph_targets(self):
        status, ctype, blob = self._post(
            "/mesh?format=glb&texture=1&morph_targets=1&texture_size=128",
            self.png,
        )
        self.assertEqual(status, 200)
        self.assertIn("gltf-binary", ctype)
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual((magic, version, total_len), (b"glTF", 2, len(blob)))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        gdoc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(len(gdoc["images"]), 1)
        self.assertEqual(len(gdoc["meshes"][0]["primitives"][0]["targets"]), 5)

    def test_rest_texture3d_png_and_json(self):
        status, ctype, raw = self._post("/texture3d?format=png&size=128", self.png)
        self.assertEqual(status, 200)
        self.assertIn("image/png", ctype)
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))

        status2, _, raw2 = self._post("/texture3d?format=json&size=128", self.png)
        self.assertEqual(status2, 200)
        jdoc = json.loads(raw2.decode("utf-8"))
        self.assertEqual(jdoc["state"], "predicted")
        self.assertEqual((jdoc["width"], jdoc["height"]), (128, 128))
        self.assertTrue(base64.b64decode(jdoc["png_base64"]).startswith(b"\x89PNG"))

    def test_cli_mesh_texture_and_morph_targets(self):
        with tempfile.TemporaryDirectory() as td:
            img_path = os.path.join(td, "fig.png")
            out_glb = os.path.join(td, "fig_tex_morph.glb")
            with open(img_path, "wb") as f:
                f.write(self.png)
            res = subprocess.run(
                [
                    sys.executable, "-m", "slice", "mesh", img_path,
                    "--format", "glb", "--texture", "--texture-size", "128",
                    "--morph-targets", "-o", out_glb,
                ],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(out_glb, "rb") as f:
                blob = f.read()
            chunk_len, _ = struct.unpack_from("<I4s", blob, 12)
            gdoc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
            self.assertEqual(len(gdoc["images"]), 1)
            self.assertEqual(len(gdoc["meshes"][0]["primitives"][0]["targets"]), 5)

    def test_viewer_contains_texture_morph_and_footlock_controls(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        for needle in ("useTex3d", "morph3d-ctrl", "dlTexPng", "lockFeet3d"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
