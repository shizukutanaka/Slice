"""Tests for the scalar-argument ranges at Slice's public entry points.

The dict-boundary series closed the caller-supplied *documents*; the
scalar knobs on the same entries were the remaining unguarded surface.
Measured on the pre-fix code, out-of-range scalars failed in the three
P-13 shapes: silently wrong output (a NaN `dt` made
`softbody.simulate_mesh` return NaN vertices as a normal result; a
NaN `area_px` came back as NaN kg labelled "estimated"; a NaN
`max_jump_torso` unlinked even identical frames; a NaN `eps` disabled
duplicate detection; negative frame dimensions produced nonsense
fractions), bare unreasoned exceptions (ZeroDivisionError for
`dt=0` / `sigma=0` / paf `width=0`, range() and int() TypeErrors for
NaN counts), and resource waste (settle_seconds=3600 asked for
864,000 solver steps; substeps_per_frame=10**6 hung per frame). The
entries now reject the meaningless values with a reasoned ValueError
at the funnel — mirroring the range contracts the REST boundary
already enforced for the same parameters (settle in (0, 5],
substeps in [1, 16], epochs in [1, 5000]) — while every previously
valid call keeps working.
"""

from __future__ import annotations

import math
import unittest

from slice import (adapt, autocrop, dedup, evaluate, extjoints, fit as fitmod,
                   framepos, ground, heatmap, horizon, ik, mask as maskmod,
                   mass, morph, motion, multiview3d, mutate, paf, people, pose,
                   reid, sample, sheet, smooth, smpl, softbody, stats,
                   topology, track)
from slice.bitmap import Bitmap
from tests.test_dict_boundaries import _sequence
from slice import anim3d

NAN = float("nan")
INF = float("inf")


def _skel():
    bmp, _ = evaluate.draw_case()
    return bmp, pose.HeuristicPoseEstimator().estimate(bmp)


def _fit():
    _, skel = _skel()
    return smpl.fit(skel, iterations=3)


class TestSoftbodyScalars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = _fit()
        cls.clip = anim3d.fit_sequence(_sequence(2))

    def test_settle_seconds_range(self):
        for bad in (NAN, INF, -INF, 0.0, -1.0, 3600.0, 5.001):
            with self.subTest(settle=bad):
                with self.assertRaises(ValueError):
                    softbody.simulate_mesh(self.fit, settle_seconds=bad)
        res = softbody.simulate_mesh(self.fit, settle_seconds=0.01)
        self.assertEqual(res["state"], "predicted")

    def test_dt_range(self):
        for bad in (0.0, -0.004, NAN, INF):
            with self.subTest(dt=bad):
                with self.assertRaises(ValueError):
                    softbody.simulate_mesh(self.fit, settle_seconds=0.01, dt=bad)

    def test_ground_y_finite(self):
        with self.assertRaises(ValueError):
            softbody.simulate_mesh(self.fit, settle_seconds=0.01, ground_y=NAN)
        res = softbody.simulate_mesh(self.fit, settle_seconds=0.01, ground_y=0.0)
        self.assertEqual(res["solver"]["ground_y_m"], 0.0)

    def test_substeps_range(self):
        for bad in (NAN, INF, 0, -3, 17, 10 ** 6, 2.5, "4", True):
            with self.subTest(substeps=bad):
                with self.assertRaises(ValueError):
                    softbody.simulate_clip(self.clip, substeps_per_frame=bad)
        res = softbody.simulate_clip(self.clip, substeps_per_frame=1)
        self.assertIn("frames", res)

    def test_train_epochs_must_be_int(self):
        samples = [([0.5] * 6, [1.0] * 3) for _ in range(4)]
        for bad in (NAN, 2.5, "3"):
            with self.subTest(epochs=bad):
                with self.assertRaises(ValueError):
                    softbody.NeuralConstitutiveModel().train(
                        samples, epochs=bad, learning_rate=0.02)
        losses = softbody.NeuralConstitutiveModel().train(
            samples, epochs=1, learning_rate=0.02)
        self.assertEqual(len(losses), 1)


class TestSmplIterations(unittest.TestCase):
    def test_iterations_range(self):
        _, skel = _skel()
        for bad in (-1, NAN, 2.5, "3"):
            with self.subTest(iterations=bad):
                with self.assertRaises(ValueError):
                    smpl.fit(skel, iterations=bad)
        # zero is an explicit "no refinement" and stays legal
        res = smpl.fit(skel, iterations=0)
        self.assertIn("betas", res)


class TestEstimateScalars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp, cls.skel = _skel()

    def test_mass_area_finite(self):
        for bad in (NAN, INF, -INF):
            with self.subTest(area=bad):
                with self.assertRaises(ValueError):
                    mass.estimate(self.skel, bad)
        for bad in (NAN, INF, -2.0):
            with self.subTest(mean_width=bad):
                with self.assertRaises(ValueError):
                    mass.estimate(self.skel, 1000.0, mean_width_px=bad)
        self.assertIsNotNone(mass.estimate(self.skel, 1000.0))

    def test_horizon_camera_height(self):
        for bad in (NAN, INF, -160.0):
            with self.subTest(camera_height=bad):
                with self.assertRaises(ValueError):
                    horizon.estimate(self.skel, camera_height_cm=bad)
        self.assertIsNotNone(horizon.estimate(self.skel)["horizon_y"])

    def test_track_threshold(self):
        for bad in (NAN, -1.0):
            with self.subTest(max_jump=bad):
                with self.assertRaises(ValueError):
                    track.track([self.skel, self.skel], max_jump_torso=bad)
        linked = track.track([self.skel, self.skel])
        self.assertEqual(linked[1]["state"], "linked")

    def test_framepos_negative_dims_are_unknown(self):
        self.assertIsNone(framepos.analyze(self.skel, -160, 300))
        self.assertIsNone(framepos.analyze(self.skel, 160, -300))
        self.assertIsNotNone(framepos.analyze(self.skel, 160, 300))

    def test_ground_negative_frame_h_not_cropped(self):
        res = ground.estimate(self.skel, frame_h=-100)
        self.assertNotEqual(res["contact"], "cropped")


class TestThresholdScalars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp, cls.skel = _skel()

    def test_dedup_eps(self):
        def doc(i, dx=0.0):
            joints = {name: {"x": x + dx, "y": y, "state": "observed"}
                      for name, (x, y) in
                      {"neck": (50, 40), "pelvis": (50, 90), "head": (50, 20)}.items()}
            return {"id": i, "skeleton": {"joints": joints}}
        docs = [doc("a"), doc("b")]
        for bad in (NAN, -0.1):
            with self.subTest(eps=bad):
                with self.assertRaises(ValueError):
                    dedup.dedup(docs, eps=bad)
        self.assertEqual(dedup.dedup(docs, eps=0.15)["n_pairs"], 1)

    def test_fit_cover_radius_and_verdict(self):
        msk = [bytearray([255] * 8) for _ in range(8)]
        with self.assertRaises(ValueError):
            fitmod.fit(self.skel, msk, cover_radius=NAN)
        with self.assertRaises(ValueError):
            fitmod.verdict({"fraction": 0.7}, min_fraction=NAN)
        self.assertEqual(fitmod.verdict({"fraction": 0.7}), "good")

    def test_confidence_floors(self):
        with self.assertRaises(ValueError):
            extjoints.derive(self.skel, min_confidence=NAN)
        bmp2, _ = evaluate.draw_case()
        skel2 = pose.HeuristicPoseEstimator().estimate(bmp2)
        with self.assertRaises(ValueError):
            motion.vectors(self.skel, skel2, min_confidence=NAN)
        with self.assertRaises(ValueError):
            people.candidates(self.bmp, min_frac=NAN)

    def test_reid_threshold(self):
        feats = {"vector": {"a": 1.0}, "predicted_features": []}
        with self.assertRaises(ValueError):
            reid.compare(feats, feats, threshold=NAN)
        self.assertTrue(reid.compare(feats, feats)["same_person"])

    def test_topology_min_hole(self):
        b = Bitmap.new(40, 40, (0, 0, 0, 255))
        for y in range(40):
            for x in range(40):
                if 5 <= x < 35 and 5 <= y < 35 and not (15 <= x < 25 and 15 <= y < 25):
                    b.set(x, y, (255, 255, 255, 255))
        with self.assertRaises(ValueError):
            topology.analyze(b, min_hole=NAN)
        self.assertEqual(topology.analyze(b, min_hole=12)["holes"], 1)

    def test_otsu_max_dist(self):
        for bad in (NAN, INF, 0.0, -1.0):
            with self.subTest(max_dist=bad):
                with self.assertRaises(ValueError):
                    adapt.otsu_threshold([1.0, 2.0, 3.0], max_dist=bad)


class TestShapeScalars(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bmp, cls.skel = _skel()

    def test_heatmap(self):
        for kw in (dict(sigma=0.0), dict(sigma=NAN), dict(sigma=-1.0),
                   dict(width=-5), dict(height=-1), dict(predicted_gain=NAN)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    heatmap.render(self.skel, **kw)
        with self.assertRaises(ValueError):
            heatmap.max_at(self.bmp, 5, 5, radius=-1)
        self.assertGreater(heatmap.render(self.skel).width, 0)

    def test_paf(self):
        for kw in (dict(stride=0), dict(stride=-1), dict(width=0.0),
                   dict(width=NAN), dict(predicted_gain=NAN)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    paf.field(self.skel, **kw)
        self.assertTrue(all(e["cells"] for e in paf.field(self.skel)[:2]))

    def test_smooth_radius(self):
        for bad in (-1, NAN, 1.5):
            with self.subTest(radius=bad):
                with self.assertRaises(ValueError):
                    smooth.smooth([self.skel, self.skel], radius=bad)
        self.assertEqual(len(smooth.smooth([self.skel, self.skel], radius=0)), 2)

    def test_sample_radius(self):
        for bad in (-1, NAN, 1.5):
            with self.subTest(radius=bad):
                with self.assertRaises(ValueError):
                    sample.sample(self.bmp, 10, 10, radius=bad)

    def test_mutate_amount(self):
        for bad in (-1, NAN, 1.5):
            with self.subTest(amount=bad):
                with self.assertRaises(ValueError):
                    mutate.add_noise(self.bmp, amount=bad)
        self.assertEqual(mutate.add_noise(self.bmp, amount=0).width, self.bmp.width)

    def test_morph_iterations(self):
        msk = [bytearray([255, 255, 0, 0]) for _ in range(4)]
        for bad in (-1, NAN, 2.5):
            with self.subTest(iterations=bad):
                with self.assertRaises(ValueError):
                    morph.open(msk, iterations=bad)
                with self.assertRaises(ValueError):
                    morph.close(msk, iterations=bad)
        self.assertEqual(morph.open(msk, iterations=0), msk)

    def test_sheet_and_to_bitmap_dims(self):
        for kw in (dict(cell=0), dict(cell=-1), dict(cell=NAN), dict(cols=0)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    sheet.sheet([self.skel], **kw)
        with self.assertRaises(ValueError):
            maskmod.to_bitmap([bytearray([1])], -1, 1)

    def test_draw_case_dims(self):
        for kw in (dict(width=-1), dict(width=NAN), dict(height=-1)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    evaluate.draw_case(**kw)

    def test_weakest_joints_n(self):
        st = {"a": {"observed_rate": 0.5}, "b": {"observed_rate": 0.9}}
        for bad in (-1, NAN, 1.5):
            with self.subTest(n=bad):
                with self.assertRaises(ValueError):
                    stats.weakest_joints(st, n=bad)
        self.assertEqual(stats.weakest_joints(st, n=1), ["a"])


class TestCameraAndIkScalars(unittest.TestCase):
    def test_orbit_rig(self):
        for kw in (dict(n_views=1), dict(n_views=NAN), dict(radius=NAN),
                   dict(radius=-1.0), dict(radius=0.0), dict(fov_deg=0.0),
                   dict(fov_deg=NAN), dict(width=0), dict(height_px=-1)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    multiview3d.orbit_rig(**kw)
        self.assertEqual(len(multiview3d.orbit_rig(n_views=3)), 3)

    def test_look_at_fov(self):
        for bad in (0.0, 180.0, NAN):
            with self.subTest(fov=bad):
                with self.assertRaises(ValueError):
                    multiview3d.Camera3D.look_at((0.0, 0.9, -3.0), fov_deg=bad)

    def test_look_at_vectors(self):
        good_pos = (0.0, 0.9, -3.0)
        good_kw = dict(target=(0.0, 0.9, 0.0), up=(0.0, 1.0, 0.0))
        bad_vectors = [
            dict(position=(NAN, 0.9, -3.0)), dict(position=(0.0, INF, -3.0)),
            dict(position=(0.0, 0.9, -INF)),
            dict(position=(10 ** 400, 0.9, -3.0)),
            dict(position=(0.0, -3.0)), dict(position=(0.0, 0.9, -3.0, 1.0)),
            dict(position=("0.0", 0.9, -3.0)), dict(position=(True, 0.9, -3.0)),
            dict(position=5.0),
            dict(target=(NAN, 0.9, 0.0)), dict(target=(0.0, 0.9, INF)),
            dict(target=(0.9, 0.0)),
            dict(up=(0.0, NAN, 0.0)), dict(up=(INF, 1.0, 0.0)),
            dict(up=(0.0, 1.0, 0.0, 0.0)),
        ]
        for kw in bad_vectors:
            args = dict(good_kw)
            args.update(kw)
            pos = args.pop("position", good_pos)
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    multiview3d.Camera3D.look_at(pos, **args)
        # valid inputs, int components included, still build a camera
        cam = multiview3d.Camera3D.look_at((0, 1, -3), target=(0, 0, 0), up=(0, 1, 0))
        self.assertTrue(math.isfinite(cam.fx))
        self.assertTrue(all(math.isfinite(c) for row in cam.R for c in row))
        self.assertTrue(all(math.isfinite(c) for c in cam.t))

    def test_camera_point_vectors(self):
        cam = multiview3d.Camera3D.look_at((0.0, 0.9, -3.0))
        bad_points = [
            ("nan", (NAN, 0.9, 0.0)),
            ("inf", (0.0, INF, 0.0)),
            ("huge_int", (10 ** 400, 0.9, 0.0)),
            ("short", (0.0, 0.9)),
            ("long", (0.0, 0.9, 0.0, 1.0)),
            ("string_component", ("0.0", 0.9, 0.0)),
            ("bool_component", (True, 0.9, 0.0)),
            ("scalar", 5.0),
            ("none", None),
        ]
        for method_name in ("world_to_cam", "project"):
            method = getattr(cam, method_name)
            for name, pt in bad_points:
                with self.subTest(method=method_name, case=name):
                    with self.assertRaisesRegex(
                            ValueError, "'pt' must have 3 finite numbers"):
                        method(pt)

        self.assertEqual(cam.world_to_cam((0, 0.9, 0)), (0.0, 0.0, 3.0))
        self.assertEqual(cam.world_to_cam([0.0, 0.9, 0.0]), (0.0, 0.0, 3.0))
        self.assertEqual(cam.project((0, 0.9, 0)), (320.0, 240.0, 3.0))

    def test_ik_lengths(self):
        with self.assertRaises(ValueError):
            ik.solve_ik((0.0, 0.0), (0.5, 0.5), NAN, 1.0)
        with self.assertRaises(ValueError):
            ik.solve_ik((0.0, 0.0), (0.5, 0.5), 1.0, 1.0, bend=NAN)
        self.assertIsNone(ik.solve_ik((0.0, 0.0), (0.5, 0.5), 0.0, 1.0))
        self.assertIsNotNone(ik.solve_ik((0.0, 0.0), (0.5, 0.5), 1.0, 1.0))

    def test_autocrop_margin(self):
        bmp, _ = evaluate.draw_case()
        for kw in (dict(margin=-0.5), dict(margin=NAN), dict(aspect=-1.0),
                   dict(aspect=NAN)):
            with self.subTest(**kw):
                with self.assertRaises(ValueError):
                    autocrop.suggest(bmp, **kw)
        self.assertEqual(autocrop.suggest(bmp)["state"], "observed")


if __name__ == "__main__":
    unittest.main()
