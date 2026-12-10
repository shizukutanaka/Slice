"""Tests for the scene/clip caller-supplied dict boundaries.

The template series closed the `template=` dict boundary; the scene
and clip dicts were the remaining caller-supplied documents with no
entry validation. Measured on the pre-fix code, the consumers failed
*silently* on malformed dicts: a NaN joint angle / translation /
quaternion was packed into the glTF binary as a NaN float (and
written as `nan` text by the BVH/USD/OBJ exporters), a NaN scene
`world_offset_m` landed in the glTF JSON extras as a bare `NaN`
token, a missing clip `betas` was silently replaced with the zero
shape by the USD/VRMA `or` defaults, an `n_frames` disagreeing with
the frame list was copied verbatim into export provenance, a bool in
`thetas` was silently read as 0/1, and a negative or NaN `fps` made
`softbody.simulate_clip` clamp its rate to 1e-6 and effectively hang
(~240M substeps per frame). Everything else escaped as a bare
KeyError / TypeError / AttributeError / IndexError /
ZeroDivisionError. The exporters now check the dicts at entry
(`anim3d.validate_clip_dict`, `scene3d.validate_scene_dict`,
`scene3d.validate_animated_scene_dict`, and
`anim3d.validate_clip_core` for the simulator's leaner contract) and
raise a reasoned ValueError, mirroring `smpl.fit` /
`anim3d.fit_sequence` / `scene3d.reconstruct_scene` output.
"""

from __future__ import annotations

import copy
import math
import unittest

from slice import anim3d, evaluate, pose, scene3d, smpl, softbody, unity, usd, vrma
from slice.skeleton import Joint, Skeleton


def _sequence(n_frames: int = 2) -> list[Skeleton]:
    bmp, _ = evaluate.draw_case()
    base = pose.HeuristicPoseEstimator().estimate(bmp)
    seq: list[Skeleton] = []
    for _ in range(n_frames):
        sk = Skeleton(base.image_width, base.image_height)
        sk.orientation = dict(base.orientation or {})
        sk.body_model = dict(base.body_model or {})
        for name, j in base.joints.items():
            sk.set(Joint(name, j.x, j.y, j.confidence, state=j.state, basis=j.basis))
        seq.append(sk)
    return seq


NAN = float("nan")


def _clip_cases():
    """(name, mutator, message marker) for malformed clips."""
    return [
        ("non_dict", lambda c: ("replace", None), "clip must be a dict"),
        ("missing_frames", lambda c: c.pop("frames"), "clip contains no frames"),
        ("empty_frames", lambda c: c.update(frames=[]), "clip contains no frames"),
        ("frame_not_dict", lambda c: c.update(frames=[3]), "must be a dict"),
        ("missing_betas", lambda c: c.pop("betas"), "'betas'"),
        ("betas_nan", lambda c: c.update(betas=[NAN] * 10), "'betas'"),
        ("betas_too_many", lambda c: c.update(betas=[0.0] * 11), "'betas'"),
        ("fps_zero", lambda c: c.update(fps=0), "'fps'"),
        ("fps_negative", lambda c: c.update(fps=-24.0), "'fps'"),
        ("fps_nan", lambda c: c.update(fps=NAN), "'fps'"),
        ("fps_missing", lambda c: c.pop("fps"), "'fps'"),
        ("frame_missing_thetas", lambda c: c["frames"][0].pop("thetas"), "'thetas'"),
        ("frame_thetas_short", lambda c: c["frames"][0].update(thetas=[0.0] * 3), "'thetas'"),
        ("frame_thetas_nan", lambda c: c["frames"][0].update(thetas=[NAN] * 72), "'thetas'"),
        ("frame_thetas_bool", lambda c: c["frames"][0].update(thetas=[True] * 72), "'thetas'"),
        ("frame_missing_transl", lambda c: c["frames"][0].pop("transl"), "'transl'"),
        ("frame_transl_short", lambda c: c["frames"][0].update(transl=[0.0, 0.0]), "'transl'"),
        ("frame_transl_nan", lambda c: c["frames"][0].update(transl=[NAN, 0.0, 0.0]), "'transl'"),
        ("frame_missing_quats", lambda c: c["frames"][0].pop("quats"), "'quats'"),
        ("frame_quats_short", lambda c: c["frames"][0].update(quats=[[0.0, 0.0, 0.0, 1.0]] * 3), "'quats'"),
        ("frame_quats_nan", lambda c: c["frames"][0].update(quats=[[NAN, 0.0, 0.0, 1.0]] * 24), "'quats'"),
        ("frame_missing_time_s", lambda c: c["frames"][0].pop("time_s"), "'time_s'"),
        ("frame_time_s_nan", lambda c: c["frames"][0].update(time_s=NAN), "'time_s'"),
        ("missing_first_fit", lambda c: c.pop("first_fit"), "'first_fit'"),
        ("first_fit_thetas_short", lambda c: c["first_fit"].update(thetas=[0.0] * 3), "'thetas'"),
        ("missing_basis", lambda c: c.pop("basis"), "'basis'"),
        ("n_frames_mismatch", lambda c: c.update(n_frames=999), "'n_frames'"),
        ("missing_duration", lambda c: c.pop("duration_s"), "'duration_s'"),
        ("missing_mean_err", lambda c: c.pop("mean_fit_error_m"), "'mean_fit_error_m'"),
    ]


class TestClipDictBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skels = _sequence(2)
        cls.clip = anim3d.fit_sequence(cls.skels)

    def _mutated(self, mut):
        clip = copy.deepcopy(self.clip)
        out = mut(clip)
        # Mutators edit in place; only the non-dict case returns a
        # ("replace", value) pair to swap the whole argument.
        if isinstance(out, tuple) and len(out) == 2 and out[0] == "replace":
            return out[1]
        return clip

    def test_clip_exporters_reject_malformed_clip(self):
        consumers = [
            ("to_animated_gltf", lambda c: anim3d.to_animated_gltf(c)),
            ("export_animated_gltf", lambda c: anim3d.export_animated_gltf(c)),
            ("export_bvh_3d", lambda c: anim3d.export_bvh_3d(c)),
            ("bvh_3d_report", lambda c: anim3d.bvh_3d_report(c)),
            ("lock_feet_and_ground", lambda c: anim3d.lock_feet_and_ground(c)),
            ("export_animated_usda", lambda c: usd.export_animated_usda(c)),
            ("to_vrma_gltf", lambda c: vrma.to_vrma_gltf(c)),
        ]
        for name, mut, marker in _clip_cases():
            bad = self._mutated(mut)
            for cname, fn in consumers:
                with self.subTest(case=name, consumer=cname):
                    with self.assertRaises(ValueError) as ctx:
                        fn(bad)
                    self.assertIn(marker, str(ctx.exception))

    def test_simulate_clip_rejects_core_violations(self):
        # The simulator's contract is leaner than the exporters'
        # (hand-built clips with only betas/fps/frames[thetas,transl,
        # time_s,frame] are its accepted shape), but the values it
        # does read are checked: in particular a negative or NaN fps
        # must raise instead of clamping to a 1e-6 rate that
        # effectively hangs the solver.
        core_cases = [
            ("non_dict", lambda c: ("replace", None), "clip must be a dict"),
            ("missing_betas", lambda c: c.pop("betas"), "'betas'"),
            ("betas_nan", lambda c: c.update(betas=[NAN] * 10), "'betas'"),
            ("fps_negative", lambda c: c.update(fps=-24.0), "'fps'"),
            ("fps_nan", lambda c: c.update(fps=NAN), "'fps'"),
            ("fps_missing", lambda c: c.pop("fps"), "'fps'"),
            ("empty_frames", lambda c: c.update(frames=[]), "clip contains no frames"),
            ("frame_thetas_nan", lambda c: c["frames"][0].update(thetas=[NAN] * 72), "'thetas'"),
            ("frame_transl_short", lambda c: c["frames"][0].update(transl=[0.0, 0.0]), "'transl'"),
            ("frame_missing_time_s", lambda c: c["frames"][0].pop("time_s"), "'time_s'"),
        ]
        for name, mut, marker in core_cases:
            bad = self._mutated(mut)
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as ctx:
                    softbody.simulate_clip(bad)
                self.assertIn(marker, str(ctx.exception))

    def test_simulate_clip_accepts_lean_hand_built_clip(self):
        # Pin the simulator's leaner contract: no quats / first_fit /
        # provenance keys are required.
        lean = {
            "betas": [0.0] * 10,
            "fps": 24.0,
            "frames": [{
                "frame": 0, "time_s": 0.0,
                "thetas": [0.0] * 72, "transl": (0.0, 0.0, 0.0),
            }],
        }
        anim3d.validate_clip_core(lean)

    def test_valid_clip_passes_all_consumers(self):
        clip = self.clip
        self.assertIn("animations", anim3d.to_animated_gltf(clip))
        self.assertTrue(anim3d.export_bvh_3d(clip).startswith("HIERARCHY"))
        self.assertEqual(anim3d.bvh_3d_report(clip)["n_frames"], 2)
        locked = anim3d.lock_feet_and_ground(clip)
        self.assertTrue(locked["foot_lock"]["enabled"])
        self.assertIn("SliceMotion", usd.export_animated_usda(clip))
        self.assertIn("animations", vrma.to_vrma_gltf(clip))
        self.assertEqual(
            unity.human_description(clip)["schema"], "slice.unity.humanoid/1.0"
        )


class TestSceneDictBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skels = _sequence(2)
        cls.scene = scene3d.reconstruct_scene([cls.skels[0]])
        cls.anim_scene = scene3d.reconstruct_animated_scene([cls.skels, cls.skels])

    def _mutated_scene(self, mut):
        scene = copy.deepcopy(self.scene)
        out = mut(scene)
        if isinstance(out, tuple) and len(out) == 2 and out[0] == "replace":
            return out[1]
        return scene

    def test_scene_exporters_reject_malformed_scene(self):
        cases = [
            ("non_dict", lambda s: ("replace", None), "scene must be a dict"),
            ("missing_people", lambda s: s.pop("people"), "no people"),
            ("people_not_list", lambda s: s.update(people={"a": 1}), "no people"),
            ("person_not_dict", lambda s: s.update(people=[3]), "person dict"),
            ("person_missing_name", lambda s: s["people"][0].pop("name"), "'name'"),
            ("person_missing_fit", lambda s: s["people"][0].pop("smpl_fit"), "'smpl_fit'"),
            ("fit_betas_nan", lambda s: s["people"][0]["smpl_fit"].update(betas=[NAN] * 10), "'betas'"),
            ("fit_missing_betas", lambda s: s["people"][0]["smpl_fit"].pop("betas"), "'betas'"),
            ("fit_thetas_nan", lambda s: s["people"][0]["smpl_fit"].update(thetas=[NAN] * 72), "'thetas'"),
            ("fit_transl_short", lambda s: s["people"][0]["smpl_fit"].update(transl=[0.0, 0.0]), "'transl'"),
            ("missing_offset", lambda s: s["people"][0].pop("world_offset_m"), "'world_offset_m'"),
            ("offset_nan", lambda s: s["people"][0].update(world_offset_m=[NAN, 0.0, 0.0]), "'world_offset_m'"),
            ("offset_short", lambda s: s["people"][0].update(world_offset_m=[0.0, 0.0]), "'world_offset_m'"),
            ("missing_distance", lambda s: s["people"][0].pop("camera_distance_m"), "'camera_distance_m'"),
            ("distance_nan", lambda s: s["people"][0].update(camera_distance_m=NAN), "'camera_distance_m'"),
        ]
        consumers = [
            ("to_scene_gltf", lambda s: scene3d.to_scene_gltf(s)),
            ("export_scene_gltf", lambda s: scene3d.export_scene_gltf(s)),
            ("export_scene_obj", lambda s: scene3d.export_scene_obj(s)),
        ]
        for name, mut, marker in cases:
            bad = self._mutated_scene(mut)
            for cname, fn in consumers:
                with self.subTest(case=name, consumer=cname):
                    with self.assertRaises(ValueError) as ctx:
                        fn(bad)
                    self.assertIn(marker, str(ctx.exception))

    def test_animated_scene_rejects_malformed(self):
        def mutated(mut):
            scene = copy.deepcopy(self.anim_scene)
            out = mut(scene)
            if isinstance(out, tuple) and len(out) == 2 and out[0] == "replace":
                return out[1]
            return scene

        cases = [
            ("non_dict", lambda s: ("replace", None), "animated scene must be a dict"),
            ("missing_people", lambda s: s.pop("people"), "no people"),
            ("person_missing_name", lambda s: s["people"][0].pop("name"), "'name'"),
            ("person_missing_clip", lambda s: s["people"][0].pop("clip"), "'clip'"),
            ("clip_frames_empty", lambda s: s["people"][0]["clip"].update(frames=[]), "clip contains no frames"),
            ("clip_thetas_nan", lambda s: s["people"][0]["clip"]["frames"][0].update(thetas=[NAN] * 72), "'thetas'"),
        ]
        for name, mut, marker in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as ctx:
                    scene3d.to_animated_scene_gltf(mutated(mut))
                self.assertIn(marker, str(ctx.exception))

    def test_valid_scenes_pass(self):
        doc = scene3d.to_scene_gltf(self.scene)
        self.assertEqual(doc["asset"]["extras"]["person_count"], 1)
        self.assertIn("o Person_01", scene3d.export_scene_obj(self.scene))
        adoc = scene3d.to_animated_scene_gltf(self.anim_scene)
        self.assertIn("animations", adoc)

    def test_fit_dict_validator(self):
        fit = {"betas": [0.0] * 10, "thetas": [0.0] * 72, "transl": [0.0, 0.0, 0.0]}
        smpl.validate_fit_dict(fit)
        # Short betas are within the consumed range (rest_joints).
        smpl.validate_fit_dict({"betas": [1, -0.25], "thetas": [0.0] * 72,
                                "transl": (0.0, 0.0, 0.0)})
        with self.assertRaises(ValueError):
            smpl.validate_fit_dict({"betas": [0.0] * 11, "thetas": [0.0] * 72,
                                    "transl": [0.0, 0.0, 0.0]})
        with self.assertRaises(ValueError):
            smpl.validate_fit_dict([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
