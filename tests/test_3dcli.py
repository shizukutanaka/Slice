"""CLI tests for `slice depth`, `slice smpl`, and `slice mesh`."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from slice import __main__ as cli
from slice import bitmap, evaluate


class TestPhase3CLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        bmp, _ = evaluate.draw_case()
        self.img = os.path.join(self.tmp.name, "fig.png")
        with open(self.img, "wb") as f:
            f.write(bitmap.encode_png(bmp))

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_depth_cli(self):
        out_path = os.path.join(self.tmp.name, "depth.json")
        rc, stdout, _ = self._run(["depth", self.img, "-o", out_path])
        self.assertEqual(rc, 0)
        doc = json.loads(stdout)
        self.assertEqual(doc["estimator"], "geometric_foreshortening")
        self.assertTrue(os.path.isfile(out_path))

    def test_smpl_cli(self):
        out_path = os.path.join(self.tmp.name, "smpl.json")
        rc, stdout, _ = self._run(["smpl", self.img, "-o", out_path])
        self.assertEqual(rc, 0)
        doc = json.loads(stdout)
        self.assertEqual(len(doc["betas"]), 10)
        self.assertEqual(len(doc["thetas"]), 72)
        self.assertTrue(os.path.isfile(out_path))

    def test_mesh_cli_gltf_and_obj(self):
        gltf_path = os.path.join(self.tmp.name, "body.gltf")
        rc, _, _ = self._run(["mesh", self.img, "-o", gltf_path])
        self.assertEqual(rc, 0)
        with open(gltf_path, encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["asset"]["version"], "2.0")
        self.assertEqual(len(doc["skins"]), 1)

        obj_path = os.path.join(self.tmp.name, "body.obj")
        rc2, _, _ = self._run(["mesh", self.img, "--format", "obj", "-o", obj_path])
        self.assertEqual(rc2, 0)
        with open(obj_path, encoding="utf-8") as f:
            obj_txt = f.read()
        self.assertIn("v ", obj_txt)
        self.assertIn("f ", obj_txt)


if __name__ == "__main__":
    unittest.main()
