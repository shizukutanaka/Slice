"""Tests for 3D REST endpoints (/depth, /smpl, /mesh) and viewer 3D hooks."""

from __future__ import annotations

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


class _TestHandler(rest.Handler):
    pass


class TestRest3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        _TestHandler.store = knowledge.KnowledgeStore(cls._tmpdir.name)
        _TestHandler.token = None
        _TestHandler.metering = None
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        bmp, _ = evaluate.draw_case()
        cls.fig_png = bitmap.encode_png(bmp)
        cls.blank_png = bitmap.encode_png(
            bitmap.Bitmap(64, 64, bytearray([240] * (64 * 64 * 3)))
        )

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls._tmpdir.cleanup()

    def setUp(self):
        _TestHandler.token = None

    def _post(self, path: str, body: bytes, token: str | None = None):
        headers = {"Content-Type": "application/octet-stream"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers,
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()

    def test_depth_endpoint(self):
        code, _, raw = self._post("/depth", self.fig_png)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["state"], "predicted")
        self.assertIn("joints", doc)
        self.assertGreater(len(doc["joints"]), 8)
        self.assertTrue(
            all(j["z_state"] == "predicted" for j in doc["joints"].values())
        )

    def test_smpl_endpoint(self):
        code, _, raw = self._post("/smpl", self.fig_png)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["state"], "predicted")
        self.assertEqual(len(doc["thetas"]), 72)
        self.assertEqual(len(doc["betas"]), 10)

    def test_mesh_json_preview_endpoint(self):
        code, _, raw = self._post("/mesh?format=json", self.fig_png)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["schema"], "slice.smpl.mesh.preview/1.0")
        self.assertEqual(doc["state"], "predicted")
        self.assertGreater(len(doc["vertices"]), 100)
        self.assertGreater(len(doc["faces"]), 100)
        self.assertEqual(len(doc["joints_3d"]), 24)
        self.assertEqual(len(doc["smpl_parents"]), 24)

    def test_softbody_endpoint(self):
        code, _, raw = self._post("/softbody?settle=0.05", self.fig_png)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["schema"], "slice.softbody/1.0")
        self.assertEqual(doc["state"], "predicted")
        self.assertGreater(doc["solver"]["particle_count"], 500)
        self.assertEqual(doc["solver"]["volume_constraint"], "closed_surface_projection")
        self.assertLess(abs(doc["solver"]["final_volume_error_percent"]), 0.01)
        self.assertGreater(doc["diagnostics"]["max_displacement_m"], 0.0)

    def test_softbody_custom_neural_model_query(self):
        raw_model = softbody.DEFAULT_MODEL.to_dict()
        raw_model["output_biases"][0] += 0.12
        raw_model["provenance"] = "REST calibration fixture"
        neural_q = quote(json.dumps(raw_model, separators=(",", ":")), safe="")
        code, _, raw = self._post(
            f"/softbody?settle=0.05&neural_model={neural_q}", self.fig_png,
        )
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        report = doc["neural_model"]
        self.assertEqual(report["provenance"], "REST calibration fixture")
        self.assertRegex(report["fingerprint_sha256"], r"^[0-9a-f]{64}$")

        with self.assertRaises(HTTPError) as ctx:
            self._post("/softbody?settle=0.05&neural_model=%7Bbad", self.fig_png)
        self.assertEqual(ctx.exception.code, 400)

    def test_softbody_train_endpoint_returns_usable_calibrated_model(self):
        samples = []
        for i in range(8):
            if i % 2:
                x = [1.0, 1.0, 1.0, 1.0, 0.5, 1.0]
                y = [1.1, 1.1, 1.1]
            else:
                x = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0]
                y = [0.7, 1.0, 0.8]
            samples.append({"input": x, "target": y})
        payload = json.dumps({
            "schema": "slice.neural-constitutive-samples/1.0",
            "provenance": "REST training measurements",
            "samples": samples,
        }).encode("utf-8")
        code, headers, raw = self._post(
            "/softbody-train?epochs=8&learning_rate=0.03&seed=3&validation_fraction=0.25&sample_name=fixture.json",
            payload,
        )
        self.assertEqual(code, 200)
        model_doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(model_doc["schema"], "slice.neural-constitutive/1.0")
        self.assertIn("REST training measurements", model_doc["provenance"])
        self.assertIn("fixture.json", model_doc["provenance"])
        training = model_doc["training"]
        self.assertEqual((training["train_count"], training["validation_count"]), (6, 2))
        self.assertLess(training["final_train_loss"], training["initial_train_loss"])
        self.assertRegex(training["fingerprint_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            headers.get("X-Slice-Neural-Model-Fingerprint"),
            training["fingerprint_sha256"],
        )
        model = softbody.NeuralConstitutiveModel.from_dict(model_doc)
        self.assertEqual(
            softbody.neural_model_report(model)["fingerprint_sha256"],
            training["fingerprint_sha256"],
        )

        neural_q = quote(json.dumps(model_doc, separators=(",", ":")), safe="")
        code, _, raw = self._post(
            f"/softbody?settle=0.03&neural_model={neural_q}", self.fig_png,
        )
        self.assertEqual(code, 200)
        simulation = json.loads(raw.decode("utf-8"))
        self.assertEqual(
            simulation["neural_model"]["fingerprint_sha256"],
            training["fingerprint_sha256"],
        )

        code, _, raw = self._post(
            "/softbody-train?epochs=1&validation_fraction=0&base_model=" + neural_q,
            payload,
        )
        self.assertEqual(code, 200)
        continued = json.loads(raw.decode("utf-8"))
        self.assertEqual(
            continued["training"]["base_fingerprint_sha256"],
            training["fingerprint_sha256"],
        )

        bad = dict(json.loads(payload.decode("utf-8")))
        bad["samples"] = [{"input": [0.0] * 6, "target": [1.4, 1.0, 1.0]}]
        with self.assertRaises(HTTPError) as ctx:
            self._post("/softbody-train", json.dumps(bad).encode("utf-8"))
        self.assertEqual(ctx.exception.code, 400)
        with self.assertRaises(HTTPError) as ctx:
            self._post("/softbody-train?epochs=0", payload)
        self.assertEqual(ctx.exception.code, 400)

    def test_mesh_softbody_json_and_gltf_endpoints(self):
        code, _, raw = self._post("/mesh?format=json&softbody=1&softbody_settle=0.05", self.fig_png)
        self.assertEqual(code, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["softbody"]["schema"], "slice.softbody/1.0")
        self.assertGreater(doc["softbody"]["diagnostics"]["max_displacement_m"], 0.0)

        code, _, gltf = self._post("/mesh?format=gltf&softbody=1&softbody_settle=0.05", self.fig_png)
        self.assertEqual(code, 200)
        gdoc = json.loads(gltf.decode("utf-8"))
        self.assertEqual(gdoc["meshes"][0]["weights"], [1.0])
        self.assertEqual(gdoc["meshes"][0]["extras"]["targetNames"], ["NeuralSurrogateSoftBody"])
        self.assertEqual(
            gdoc["asset"]["extras"]["softbody"]["solver"]["volume_constraint"],
            "closed_surface_projection",
        )

    def test_mesh_glb_gltf_and_obj_endpoints(self):
        code, hdrs, glb = self._post("/mesh?format=glb", self.fig_png)
        self.assertEqual(code, 200)
        self.assertIn("model/gltf-binary", hdrs.get("Content-Type", ""))
        magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(glb))

        code, hdrs, gltf = self._post("/mesh?format=gltf", self.fig_png)
        self.assertEqual(code, 200)
        self.assertIn("model/gltf+json", hdrs.get("Content-Type", ""))
        gdoc = json.loads(gltf.decode("utf-8"))
        self.assertEqual(gdoc["asset"]["version"], "2.0")
        self.assertEqual(len(gdoc["skins"][0]["joints"]), 24)

        code, _, obj = self._post("/mesh?format=obj", self.fig_png)
        self.assertEqual(code, 200)
        text = obj.decode("utf-8")
        self.assertIn("\nv ", text)
        self.assertIn("\nf ", text)

    def test_mesh_errors_and_auth(self):
        with self.assertRaises(HTTPError) as ctx:
            self._post("/mesh?format=stl", self.fig_png)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/depth", b"not-an-image")
        self.assertEqual(ctx.exception.code, 415)

        with self.assertRaises(HTTPError) as ctx:
            self._post("/smpl", self.blank_png)
        self.assertEqual(ctx.exception.code, 422)

        _TestHandler.token = "secret-3d"
        with self.assertRaises(HTTPError) as ctx:
            self._post("/mesh?format=json", self.fig_png)
        self.assertEqual(ctx.exception.code, 401)

        code, _, _ = self._post("/mesh?format=json", self.fig_png, token="secret-3d")
        self.assertEqual(code, 200)

    def test_viewer_html_contains_3d_controls(self):
        with urlopen(f"http://127.0.0.1:{self.port}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn('id="mode3d"', html)
        self.assertIn('id="cv3d"', html)
        self.assertIn("/mesh?format=json", html)
        self.assertIn("downloadMesh('glb'", html)
        self.assertIn('id="softbody3d"', html)
        self.assertIn('id="neuralModelFile"', html)
        self.assertIn('id="neuralTrainFile"', html)
        self.assertIn('id="downloadNeuralModel"', html)
        self.assertIn('function softbodyQuery', html)
        self.assertIn('encodeURIComponent(neuralModelJson)', html)
        self.assertIn('/softbody-train?epochs=100', html)


if __name__ == "__main__":
    unittest.main()
