"""Tests for POST /scene3d (multi-person 3D scene REST endpoint)."""

import json
import struct
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from slice import bitmap, evaluate, knowledge, rest, softbody


def _make_two_person_png() -> bytes:
    """Composite two distinct synthetic figures side by side on one canvas."""
    a, _ = evaluate.draw_case(pose="stand")
    b, _ = evaluate.draw_case(pose="arms_up")
    w = a.width + b.width + 60
    h = max(a.height, b.height)
    bg = (240, 240, 240, 255)
    px = bytearray(bg) * (w * h)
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
    return bitmap.encode_png(bitmap.Bitmap(w, h, bytes(px)))


class TestRestScene3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        rest.Handler.store = knowledge.KnowledgeStore(cls._tmp.name)
        rest.Handler.token = None
        rest.Handler.metering = None
        cls._httpd = ThreadingHTTPServer(("127.0.0.1", 0), rest.Handler)
        cls.port = cls._httpd.server_address[1]
        cls._thread = threading.Thread(target=cls._httpd.serve_forever, daemon=True)
        cls._thread.start()
        cls.png_two = _make_two_person_png()

    @classmethod
    def tearDownClass(cls):
        cls._httpd.shutdown()
        cls._httpd.server_close()
        cls._tmp.cleanup()

    def _post(self, path: str, body: bytes, headers=None):
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers or {},
            method="POST",
        )
        with urlopen(req, timeout=45) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def test_scene3d_json_preview(self):
        code, _, raw = self._post("/scene3d?format=json", self.png_two)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["schema"], "slice.scene3d.preview/1.0")
        self.assertEqual(doc["state"], "predicted")
        self.assertEqual(doc["person_count"], 2)
        self.assertEqual(len(doc["people"]), 2)
        self.assertEqual(len(doc["pairwise_distances_m"]), 1)
        self.assertGreater(doc["pairwise_distances_m"][0]["distance_m"], 0.4)
        self.assertNotEqual(doc["people"][0]["color"], doc["people"][1]["color"])
        for p in doc["people"]:
            self.assertGreater(len(p["vertices"]), 100)
            self.assertGreater(len(p["faces"]), 100)
            self.assertEqual(len(p["joints_3d"]), 24)

    def test_scene3d_softbody_json_and_gltf(self):
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "scene REST calibration fixture"
        neural_q = quote(json.dumps(raw_model, separators=(",", ":")), safe="")
        code, _, raw = self._post(
            f"/scene3d?format=json&softbody=1&neural_model={neural_q}", self.png_two,
        )
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(doc["people"]), 2)
        for person in doc["people"]:
            self.assertEqual(person["softbody"]["schema"], "slice.softbody/1.0")
            self.assertGreater(person["softbody"]["diagnostics"]["max_displacement_m"], 0.0)
            self.assertEqual(
                person["softbody"]["neural_model"]["provenance"],
                "scene REST calibration fixture",
            )

        code, _, raw_gltf = self._post("/scene3d?format=gltf&softbody=1", self.png_two)
        self.assertEqual(code, 200)
        gdoc = json.loads(raw_gltf.decode("utf-8"))
        self.assertEqual(len(gdoc["meshes"]), 2)
        for mesh_doc in gdoc["meshes"]:
            self.assertEqual(len(mesh_doc["primitives"][0]["targets"]), 1)
            self.assertEqual(mesh_doc["weights"], [1.0])
            self.assertEqual(mesh_doc["extras"]["targetNames"], ["NeuralSurrogateSoftBody"])

    def test_scene3d_glb_gltf_and_obj(self):
        code, hdrs, blob = self._post("/scene3d?format=glb", self.png_two)
        self.assertEqual(code, 200)
        self.assertEqual(hdrs.get("Content-Type"), "model/gltf-binary")
        magic, version, total_len = struct.unpack_from("<4sII", blob, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(blob))
        chunk_len, chunk_type = struct.unpack_from("<I4s", blob, 12)
        self.assertEqual(chunk_type, b"JSON")
        gltf_doc = json.loads(blob[20:20 + chunk_len].decode("utf-8"))
        self.assertEqual(len(gltf_doc["skins"]), 2)
        self.assertEqual(len(gltf_doc["meshes"]), 2)

        code, _, raw_gltf = self._post("/scene3d?format=gltf", self.png_two)
        self.assertEqual(code, 200)
        gdoc = json.loads(raw_gltf.decode("utf-8"))
        self.assertEqual(len(gdoc["skins"]), 2)

        code, _, raw_obj = self._post("/scene3d?format=obj", self.png_two)
        self.assertEqual(code, 200)
        txt = raw_obj.decode("utf-8")
        self.assertIn("o Person_01", txt)
        self.assertIn("o Person_02", txt)

    def test_scene3d_errors_and_auth(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/scene3d?format=fbx", self.png_two)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/scene3d?top_k=99", self.png_two)
        self.assertEqual(ctx.exception.code, 400)

        blank = bitmap.encode_png(
            bitmap.Bitmap(64, 64, bytes([255, 255, 255, 255]) * (64 * 64))
        )
        with self.assertRaises(HTTPError) as ctx:
            self._post("/scene3d?format=json", blank)
        self.assertEqual(ctx.exception.code, 422)

        rest.Handler.token = "scene3d-secret"
        try:
            with self.assertRaises(HTTPError) as ctx:
                self._post("/scene3d?format=json", self.png_two)
            self.assertEqual(ctx.exception.code, 401)
            code, _, _ = self._post(
                "/scene3d?format=json",
                self.png_two,
                headers={"Authorization": "Bearer scene3d-secret"},
            )
            self.assertEqual(code, 200)
        finally:
            rest.Handler.token = None


if __name__ == "__main__":
    unittest.main()
