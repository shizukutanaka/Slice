"""Multi-frame 3D SMPL-24 animation fitting and glTF 2.0 / GLB / 3D BVH export.

Turns a sequence of 2D Slice Skeletons into a temporally coherent 3D
SMPL-24 animation clip with:

- Consensus body shape (`betas`, median across frames) so body proportions
  remain constant across the clip.
- Sign-continuous unit quaternion tracks on all 24 SMPL joints plus root
  translation.
- Animated skinned **glTF 2.0** (`to_animated_gltf` / `export_animated_gltf`)
  and binary **GLB** (`export_animated_glb`) with `animations[0]` ready
  for Blender, Unity (`glTFast`), Godot, and web 3D viewers.
- Multi-frame **3D BVH** (`export_bvh_3d`) with true 3D ZXY Euler channels
  and a provenance sidecar (`bvh_3d_report`).

Honesty contract: every 3D joint rotation, translation, and mesh surface
is marked `state = "predicted"` because depth and body shape are inferred
from monocular 2D poses.
"""

from __future__ import annotations

import base64
import json
import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from . import depth, mesh, smpl
from .skeleton import PREDICTED, Skeleton

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


def _median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _smooth_series(series: Sequence[Sequence[float]], window: int) -> List[List[float]]:
    """Centered moving average with clamped endpoints."""
    n = len(series)
    if n <= 2 or window <= 1:
        return [list(v) for v in series]
    half = window // 2
    dim = len(series[0])
    out: List[List[float]] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n - 1, i + half)
        cnt = float(hi - lo + 1)
        avg = [sum(series[k][d] for k in range(lo, hi + 1)) / cnt for d in range(dim)]
        out.append(avg)
    return out


def rotmat_to_euler_zxy_deg(R: smpl.Mat3) -> Tuple[float, float, float]:
    """Decompose rotation matrix R = Rz(z) @ Rx(x) @ Ry(y) into (rz, rx, ry) degrees."""
    sx = max(-1.0, min(1.0, R[2][1]))
    rx = math.asin(sx)
    cx = math.cos(rx)
    if abs(cx) > 1e-6:
        rz = math.atan2(-R[0][1], R[1][1])
        ry = math.atan2(-R[2][0], R[2][2])
    else:
        # Gimbal lock at rx = ±90 deg
        rz = math.atan2(R[1][0], R[0][0])
        ry = 0.0
    return (math.degrees(rz), math.degrees(rx), math.degrees(ry))


def euler_zxy_deg_to_rotmat(rz_deg: float, rx_deg: float, ry_deg: float) -> smpl.Mat3:
    """Compose R = Rz(rz) @ Rx(rx) @ Ry(ry) from degrees (inverse of rotmat_to_euler_zxy_deg)."""
    cz, sz = math.cos(math.radians(rz_deg)), math.sin(math.radians(rz_deg))
    cx, sx = math.cos(math.radians(rx_deg)), math.sin(math.radians(rx_deg))
    cy, sy = math.cos(math.radians(ry_deg)), math.sin(math.radians(ry_deg))
    Rz = ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0))
    Rx = ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx))
    Ry = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))

    def _mm(A: smpl.Mat3, B: smpl.Mat3) -> smpl.Mat3:
        return tuple(
            tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3))
            for i in range(3)
        )

    return _mm(_mm(Rz, Rx), Ry)


def _fk_for_clip(
    betas: Sequence[float],
    thetas: Sequence[float],
    transl: Sequence[float],
    template: Optional[dict] = None,
) -> dict:
    kw = {}
    if template is not None:
        if "j_template" in template:
            kw["j_template"] = template["j_template"]
        if "j_shapedirs" in template:
            kw["j_shapedirs"] = template["j_shapedirs"]
    return smpl.forward_kinematics(betas, thetas, transl, **kw)


def _validate_clip_frame(frame: object, index: int, *, full: bool) -> None:
    label = f"clip['frames'][{index}]"
    if not isinstance(frame, dict):
        raise ValueError(f"{label} must be a dict as produced by fit_sequence")
    if "thetas" not in frame:
        raise ValueError(f"{label} is missing required key 'thetas'")
    smpl._validate_thetas(frame["thetas"], f"{label}['thetas']")
    if "transl" not in frame:
        raise ValueError(f"{label} is missing required key 'transl'")
    smpl._validate_transl(frame["transl"], f"{label}['transl']")
    if "time_s" not in frame:
        raise ValueError(f"{label} is missing required key 'time_s'")
    if not smpl._is_float32_number(frame["time_s"]):
        raise ValueError(
            f"{label}['time_s'] must be a finite number "
            "within the float32 range"
        )
    if full:
        if "quats" not in frame:
            raise ValueError(f"{label} is missing required key 'quats'")
        quats = frame["quats"]
        if not isinstance(quats, (list, tuple)) or len(quats) != smpl.NUM_JOINTS:
            raise ValueError(
                f"{label}['quats'] must have {smpl.NUM_JOINTS} quaternions"
            )
        for j, q in enumerate(quats):
            if not isinstance(q, (list, tuple)) or len(q) != 4:
                raise ValueError(
                    f"{label}['quats'][{j}] must be a 4-element list "
                    "of finite numbers"
                )
            if any(not smpl._is_float32_number(c) for c in q):
                raise ValueError(
                    f"{label}['quats'][{j}] must contain only finite "
                    "numbers within the float32 range"
                )


def validate_clip_core(clip: dict) -> None:
    """Check the subset of the clip invariants the soft-body clip
    simulator relies on, raising ValueError on any violation.

    `softbody.simulate_clip` reads only `betas`, `fps`, and each
    frame's `thetas` / `transl` / `time_s` (plus the frame index it
    copies into its result), so hand-built clips carrying just those
    fields stay valid here even though the exporters require the full
    `fit_sequence` shape (`validate_clip_dict`). The one check that is
    not a shape mirror is `fps`: the simulator's
    `max(1e-6, float(fps))` clamp turns a zero, negative, or NaN fps
    into a 1e-6 rate, i.e. a ~240M-substep frame step that effectively
    hangs, so a non-positive or non-finite fps is rejected instead of
    clamped.
    """
    if not isinstance(clip, dict):
        raise ValueError("clip must be a dict as produced by fit_sequence")
    if "betas" not in clip:
        raise ValueError("clip is missing required key 'betas'")
    smpl._validate_betas(clip["betas"], "clip['betas']")
    if "fps" not in clip:
        raise ValueError("clip is missing required key 'fps'")
    fps = clip["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) \
            or not math.isfinite(fps) or fps <= 0:
        raise ValueError("clip['fps'] must be a positive finite number")
    frames = clip.get("frames")
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError("clip contains no frames")
    for i, frame in enumerate(frames):
        _validate_clip_frame(frame, i, full=False)
        if "frame" not in frame:
            raise ValueError(
                f"clip['frames'][{i}] is missing required key 'frame'"
            )
        if isinstance(frame["frame"], bool) \
                or not isinstance(frame["frame"], int):
            raise ValueError(f"clip['frames'][{i}]['frame'] must be an int")


def validate_clip_dict(clip: dict) -> None:
    """Check a caller-supplied clip dict against the invariants
    `fit_sequence` guarantees, raising ValueError on any violation.

    A clip dict handed straight to the animated exporters bypasses
    `fit_sequence`, the one boundary that rejects malformed clips, and
    the consumers themselves do not defend against a malformed dict —
    mostly they fail *silently* on one: a NaN joint angle, translation,
    or quaternion is packed into the glTF binary as a NaN float (and
    written as `nan` text by the BVH/USD exporters), a missing
    `betas` is silently replaced with the zero shape by the USD/VRMA
    exporters' `or` default, an `n_frames` that disagrees with the
    frame list is copied verbatim into the export provenance, and a
    bool in `thetas` is silently read as 0/1 — while a missing key
    escapes as a bare KeyError and a short `transl` as a bare
    IndexError. Each check below mirrors a value `fit_sequence`
    emits, so the pass-through boundary rejects what the producer
    never produces; nothing is repaired and the dict is not mutated.
    """
    validate_clip_core(clip)
    frames = clip["frames"]
    for i, frame in enumerate(frames):
        _validate_clip_frame(frame, i, full=True)
    if "first_fit" not in clip:
        raise ValueError("clip is missing required key 'first_fit'")
    smpl.validate_fit_dict(clip["first_fit"], "clip['first_fit']")
    if "basis" not in clip:
        raise ValueError("clip is missing required key 'basis'")
    if not isinstance(clip["basis"], str):
        raise ValueError("clip['basis'] must be a string")
    if "n_frames" not in clip:
        raise ValueError("clip is missing required key 'n_frames'")
    n_frames = clip["n_frames"]
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) \
            or n_frames != len(frames):
        raise ValueError("clip['n_frames'] must equal the number of frames")
    if "duration_s" not in clip:
        raise ValueError("clip is missing required key 'duration_s'")
    duration = clip["duration_s"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) \
            or not math.isfinite(duration) or duration < 0:
        raise ValueError("clip['duration_s'] must be a finite number >= 0")
    if "mean_fit_error_m" not in clip:
        raise ValueError("clip is missing required key 'mean_fit_error_m'")
    mean_err = clip["mean_fit_error_m"]
    if isinstance(mean_err, bool) or not isinstance(mean_err, (int, float)) \
            or not math.isfinite(mean_err):
        raise ValueError("clip['mean_fit_error_m'] must be a finite number")


def lock_feet_and_ground(
    clip: dict,
    *,
    ground_y: float = 0.0,
    contact_height_m: float = 0.045,
    stance_speed_mps: float = 0.65,
    template: Optional[dict] = None,
) -> dict:
    """Apply ground-contact snapping and stance foot-locking to an anim3d clip.

    Returns a new clip dict with adjusted per-frame root translations (`transl`)
    and a `foot_lock` diagnostics summary (before/after floor penetration and
    stance foot slide in meters).

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `clip` is a clip dict as produced by `fit_sequence`, checked with
    `validate_clip_dict`.
    """
    validate_clip_dict(clip)
    if template:
        smpl.validate_template_dict(template)
    frames_in = clip["frames"]

    betas = clip["betas"]
    fps = max(1e-6, float(clip.get("fps") or 24.0))
    dt = 1.0 / fps
    j_names = list(smpl.SMPL_JOINTS)
    l_idx = j_names.index("left_foot") if "left_foot" in j_names else 10
    r_idx = j_names.index("right_foot") if "right_foot" in j_names else 11
    la_idx = j_names.index("left_ankle") if "left_ankle" in j_names else 7
    ra_idx = j_names.index("right_ankle") if "right_ankle" in j_names else 8
    foot_all = (la_idx, ra_idx, l_idx, r_idx)

    def _measure_feet(transl_list: Sequence[Sequence[float]]):
        lefts, rights, min_ys = [], [], []
        for fr, tr in zip(frames_in, transl_list):
            fk = _fk_for_clip(betas, fr["thetas"], tr, template)
            joints = fk["joints"]
            lefts.append(joints[l_idx])
            rights.append(joints[r_idx])
            min_ys.append(min(joints[k][1] for k in foot_all))
        return lefts, rights, min_ys

    orig_transl = [list(map(float, fr["transl"])) for fr in frames_in]
    l_pre, r_pre, min_y_pre = _measure_feet(orig_transl)

    pen_before = max(0.0, max(float(ground_y) - y for y in min_y_pre))

    # Step 1: snap lowest foot/ankle contact cleanly onto ground_y per frame.
    adj_transl = [
        [tr[0], tr[1] + (float(ground_y) - my), tr[2]]
        for tr, my in zip(orig_transl, min_y_pre)
    ]
    l_mid, r_mid, _ = _measure_feet(adj_transl)

    # Step 2: detect stance frames per foot (near ground + low horizontal speed).
    n = len(frames_in)
    stance_l = [False] * n
    stance_r = [False] * n
    for i in range(n):
        near_l = (l_mid[i][1] - float(ground_y)) <= contact_height_m
        near_r = (r_mid[i][1] - float(ground_y)) <= contact_height_m
        if i == 0:
            stance_l[i] = near_l
            stance_r[i] = near_r
        else:
            vl = math.hypot(l_mid[i][0] - l_mid[i - 1][0], l_mid[i][2] - l_mid[i - 1][2]) / dt
            vr = math.hypot(r_mid[i][0] - r_mid[i - 1][0], r_mid[i][2] - r_mid[i - 1][2]) / dt
            stance_l[i] = near_l and vl <= stance_speed_mps
            stance_r[i] = near_r and vr <= stance_speed_mps

    def _mean_stance_slide(lefts, rights) -> float:
        slides = []
        for i in range(1, n):
            if stance_l[i] and stance_l[i - 1]:
                slides.append(math.hypot(lefts[i][0] - lefts[i - 1][0], lefts[i][2] - lefts[i - 1][2]))
            if stance_r[i] and stance_r[i - 1]:
                slides.append(math.hypot(rights[i][0] - rights[i - 1][0], rights[i][2] - rights[i - 1][2]))
        return (sum(slides) / len(slides)) if slides else 0.0

    slide_before = _mean_stance_slide(l_pre, r_pre)

    # Step 3: eliminate horizontal slide on planted feet via cumulative root XZ compensation.
    acc_dx = 0.0
    acc_dz = 0.0
    for i in range(1, n):
        dxs: List[float] = []
        dzs: List[float] = []
        if stance_l[i] and stance_l[i - 1]:
            dxs.append(l_mid[i][0] - l_mid[i - 1][0])
            dzs.append(l_mid[i][2] - l_mid[i - 1][2])
        if stance_r[i] and stance_r[i - 1]:
            dxs.append(r_mid[i][0] - r_mid[i - 1][0])
            dzs.append(r_mid[i][2] - r_mid[i - 1][2])
        if dxs:
            acc_dx -= sum(dxs) / len(dxs)
            acc_dz -= sum(dzs) / len(dzs)
        adj_transl[i][0] += acc_dx
        adj_transl[i][2] += acc_dz

    l_post, r_post, min_y_post = _measure_feet(adj_transl)
    pen_after = max(0.0, max(float(ground_y) - y for y in min_y_post))
    slide_after = _mean_stance_slide(l_post, r_post)

    new_frames = []
    for fr, tr in zip(frames_in, adj_transl):
        nfr = dict(fr)
        nfr["transl"] = [round(float(c), 5) for c in tr]
        new_frames.append(nfr)

    out = dict(clip)
    out["frames"] = new_frames
    if "first_fit" in out and new_frames:
        ff = dict(out["first_fit"])
        ff["transl"] = list(new_frames[0]["transl"])
        out["first_fit"] = ff
    out["foot_lock"] = {
        "enabled": True,
        "state": PREDICTED,
        "ground_y_m": round(float(ground_y), 4),
        "stance_frames_l": sum(1 for s in stance_l if s),
        "stance_frames_r": sum(1 for s in stance_r if s),
        "floor_penetration_before_m": round(pen_before, 5),
        "floor_penetration_after_m": round(pen_after, 5),
        "foot_slide_before_m": round(slide_before, 5),
        "foot_slide_after_m": round(slide_after, 5),
    }
    return out


def fit_sequence(
    skeletons: Sequence[Skeleton],
    *,
    fps: float = 24.0,
    smooth_window: int = 3,
    template: Optional[dict] = None,
    model: Optional[str] = None,
    iterations: int = 10,
    lock_feet: bool = False,
    ground_y: float = 0.0,
) -> dict:
    """Fit a temporally coherent SMPL-24 3D animation clip to a skeleton sequence."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not skeletons:
        raise ValueError("skeletons sequence must not be empty")

    raw_fits: List[dict] = []
    for skel in skeletons:
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(
            skel,
            depth_result=d_res,
            template=template,
            model=model,
            iterations=iterations,
        )
        raw_fits.append(fit_res)

    # Consensus shape betas (component-wise median across all frames)
    betas = [
        round(_median([f["betas"][k] for f in raw_fits]), 5)
        for k in range(smpl.NUM_BETAS)
    ]

    thetas_seq = _smooth_series([f["thetas"] for f in raw_fits], smooth_window)
    transl_seq = _smooth_series([f["transl"] for f in raw_fits], smooth_window)

    # Convert each frame's axis-angles to sign-continuous unit quaternions
    quats_seq: List[List[Quat]] = []
    prev_quats: Optional[List[Quat]] = None
    for thetas in thetas_seq:
        frame_q: List[Quat] = []
        for j in range(smpl.NUM_JOINTS):
            aa = (thetas[3 * j], thetas[3 * j + 1], thetas[3 * j + 2])
            q = smpl.rotmat_to_quat(smpl.rodrigues(aa))
            if prev_quats is not None:
                pq = prev_quats[j]
                if q[0] * pq[0] + q[1] * pq[1] + q[2] * pq[2] + q[3] * pq[3] < 0.0:
                    q = (-q[0], -q[1], -q[2], -q[3])
            frame_q.append(q)
        quats_seq.append(frame_q)
        prev_quats = frame_q

    n_frames = len(raw_fits)
    frames: List[dict] = []
    for i in range(n_frames):
        frames.append({
            "frame": i,
            "time_s": round(i / float(fps), 6),
            "thetas": [round(float(x), 5) for x in thetas_seq[i]],
            "transl": [round(float(x), 5) for x in transl_seq[i]],
            "quats": [[round(float(c), 6) for c in q] for q in quats_seq[i]],
            "fit_error_m": raw_fits[i].get("fit_error_m"),
        })

    mean_err = sum(
        float(f["fit_error_m"]) for f in frames if f["fit_error_m"] is not None
    ) / max(1, n_frames)

    clip = {
        "schema": "slice.smpl.anim3d/1.0",
        "state": PREDICTED,
        "model_source": raw_fits[0].get("model_source", "slice_neutral_smpl24"),
        "basis": (
            f"per-frame geometric monocular depth + SMPL-24 fitting with "
            f"median consensus betas and window={smooth_window} temporal smoothing"
        ),
        "fps": float(fps),
        "n_frames": n_frames,
        "duration_s": round((n_frames - 1) / float(fps), 6) if n_frames > 1 else 0.0,
        "betas": betas,
        "mean_fit_error_m": round(mean_err, 5),
        "frames": frames,
        "first_fit": {
            **raw_fits[0],
            "betas": betas,
            "thetas": frames[0]["thetas"],
            "transl": frames[0]["transl"],
        },
    }
    if lock_feet:
        clip = lock_feet_and_ground(clip, ground_y=ground_y, template=template)
    return clip


def to_animated_gltf(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedBody",
    clip_name: str = "SliceMotion",
    softbody_result: Optional[dict] = None,
    softbody_basis: int = 12,
) -> dict:
    """Build a self-contained animated skinned glTF 2.0 document with `animations[0]`.

    `mesh_data` is an optional prebuilt rest mesh forwarded to
    `mesh.to_skinned_gltf` as its `mesh=`: a dict from
    `mesh.build_mesh` or `mesh.load_mesh_template`, validated there
    with `mesh.validate_mesh_dict` when caller-supplied.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `softbody_result` is an optional result dict from
    `softbody.simulate_clip`. Its per-frame `rest_deltas` become morph
    targets whose rows are validated downstream (by
    `softbody.compress_frame_deltas` and by
    `mesh.to_skinned_gltf`'s morph-target checks), and its provenance
    keys are validated by `softbody.compact_report`; the frame
    structure itself (dict frames carrying `frame` and `rest_deltas`)
    is checked here so a malformed frame fails with a ValueError
    instead of a bare KeyError in the uncompressed fallback path.

    `clip` is a clip dict as produced by `fit_sequence`, checked with
    `validate_clip_dict`.
    """
    validate_clip_dict(clip)
    frames = clip["frames"]
    if not frames:
        raise ValueError("clip contains no frames")
    betas = clip["betas"]
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    softbody_targets: List[dict] = []
    softbody_report = None
    softbody_weight_rows: Optional[List[List[float]]] = None
    if softbody_result is not None:
        from . import softbody as softbody_mod

        if not isinstance(softbody_result, dict):
            raise ValueError(
                "softbody_result must be a dict as produced by "
                "softbody.simulate_clip"
            )
        sb_frames = softbody_result.get("frames") or []
        if len(sb_frames) != len(frames):
            raise ValueError("softbody frame count must match clip frame count")
        for sb_fr in sb_frames:
            if not isinstance(sb_fr, dict):
                raise ValueError(
                    "softbody frames must be dicts as produced by "
                    "softbody.simulate_clip"
                )
            if "frame" not in sb_fr:
                raise ValueError("softbody frames must include frame indices")
            if len(sb_fr.get("rest_deltas") or ()) == 0:
                raise ValueError("softbody frames must include rest_deltas")
        compression = softbody_mod.compress_frame_deltas(
            [sb_fr["rest_deltas"] for sb_fr in sb_frames],
            max_basis=softbody_basis,
        )
        if compression is not None:
            for bi, deltas in enumerate(compression["basis_deltas"]):
                softbody_targets.append({
                    "name": f"SoftBodyBasis{bi}",
                    "deltas": deltas,
                    "weight": 0.0,
                })
            softbody_weight_rows = compression["coefficients"]
        else:
            for sb_fr in sb_frames:
                softbody_targets.append({
                    "name": f"SoftBodyFrame{sb_fr['frame']}",
                    "deltas": sb_fr["rest_deltas"],
                    "weight": 0.0,
                })
        softbody_report = softbody_mod.compact_report(softbody_result)
        if compression is not None:
            softbody_report["morph_compression"] = compression["report"]

    doc = mesh.to_skinned_gltf(
        clip["first_fit"],
        mesh=mesh_data,
        template=template,
        name=name,
        extra_morph_targets=softbody_targets or None,
        softbody_report=softbody_report,
    )

    uri = doc["buffers"][0]["uri"]
    prefix = "data:application/octet-stream;base64,"
    buf = bytearray(base64.b64decode(uri[len(prefix):]))
    views = doc["bufferViews"]
    accessors = doc["accessors"]

    def _append_view(raw: bytes) -> int:
        pad = (-len(buf)) % 4
        if pad:
            buf.extend(b"\x00" * pad)
        offset = len(buf)
        buf.extend(raw)
        idx = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        return idx

    # Keyframe timestamps (SCALAR FLOAT)
    times = [float(f["time_s"]) for f in frames]
    t_raw = struct.pack(f"<{len(times)}f", *times)
    bv_t = _append_view(t_raw)
    acc_time = len(accessors)
    accessors.append({
        "bufferView": bv_t,
        "componentType": 5126,
        "count": len(times),
        "type": "SCALAR",
        "min": [min(times)],
        "max": [max(times)],
    })

    samplers: List[dict] = []
    channels: List[dict] = []

    # Root translation channel (node 0 = pelvis)
    t_vals: List[float] = []
    for f in frames:
        tr = f["transl"]
        t_vals.extend((rest[0][0] + tr[0], rest[0][1] + tr[1], rest[0][2] + tr[2]))
    bv_tr = _append_view(struct.pack(f"<{len(t_vals)}f", *t_vals))
    acc_tr = len(accessors)
    accessors.append({
        "bufferView": bv_tr,
        "componentType": 5126,
        "count": len(frames),
        "type": "VEC3",
    })
    s_tr = len(samplers)
    samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_tr})
    channels.append({"sampler": s_tr, "target": {"node": 0, "path": "translation"}})

    # Rotation quaternion channel for each of the 24 SMPL joints
    for j in range(smpl.NUM_JOINTS):
        q_vals: List[float] = []
        for f in frames:
            q_vals.extend(f["quats"][j])
        bv_q = _append_view(struct.pack(f"<{len(q_vals)}f", *q_vals))
        acc_q = len(accessors)
        accessors.append({
            "bufferView": bv_q,
            "componentType": 5126,
            "count": len(frames),
            "type": "VEC4",
        })
        s_idx = len(samplers)
        samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_q})
        channels.append({"sampler": s_idx, "target": {"node": j, "path": "rotation"}})

    # Optional neural surrogate soft-body vertex animation. Short clips keep one exact
    # morph target per frame; suitable longer clips use an orthonormal low-rank
    # basis whose coefficients are animated through the same glTF weights channel.
    if softbody_targets:
        weight_vals: List[float] = []
        n_targets = len(softbody_targets)
        if softbody_weight_rows is not None:
            if len(softbody_weight_rows) != len(frames):
                raise ValueError("softbody compression coefficient count must match clip frames")
            for row in softbody_weight_rows:
                if len(row) != n_targets:
                    raise ValueError("softbody compression coefficient width must match morph targets")
                weight_vals.extend(float(v) for v in row)
        else:
            for fi in range(len(frames)):
                for ti in range(n_targets):
                    weight_vals.append(1.0 if fi == ti else 0.0)
        bv_w = _append_view(struct.pack(f"<{len(weight_vals)}f", *weight_vals))
        acc_w = len(accessors)
        accessors.append({
            "bufferView": bv_w,
            "componentType": 5126,
            "count": len(weight_vals),
            "type": "SCALAR",
            "min": [min(weight_vals, default=0.0)],
            "max": [max(weight_vals, default=0.0)],
        })
        s_w = len(samplers)
        samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_w})
        mesh_node = next(i for i, node in enumerate(doc["nodes"]) if node.get("mesh") == 0)
        channels.append({"sampler": s_w, "target": {"node": mesh_node, "path": "weights"}})

    doc["animations"] = [{
        "name": clip_name,
        "channels": channels,
        "samplers": samplers,
        "extras": {
            "state": PREDICTED,
            "fps": clip["fps"],
            "n_frames": clip["n_frames"],
            "basis": clip["basis"],
            **({"softbody": softbody_report} if softbody_report else {}),
        },
    }]
    doc["asset"]["extras"]["schema"] = "slice.smpl.anim3d/gltf"
    doc["asset"]["extras"]["fps"] = clip["fps"]
    doc["asset"]["extras"]["n_frames"] = clip["n_frames"]
    doc["buffers"][0] = {
        "byteLength": len(buf),
        "uri": prefix + base64.b64encode(bytes(buf)).decode("ascii"),
    }
    return doc


def export_animated_gltf(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedBody",
    clip_name: str = "SliceMotion",
    softbody_result: Optional[dict] = None,
    softbody_basis: int = 12,
) -> str:
    """Animated skinned glTF 2.0 JSON string.

    A caller-supplied `mesh_data` is validated as in `to_animated_gltf`.
    """
    doc = to_animated_gltf(
        clip, mesh_data=mesh_data, template=template, name=name, clip_name=clip_name,
        softbody_result=softbody_result, softbody_basis=softbody_basis,
    )
    return json.dumps(doc, indent=2)


def export_animated_glb(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedBody",
    clip_name: str = "SliceMotion",
    softbody_result: Optional[dict] = None,
    softbody_basis: int = 12,
) -> bytes:
    """Animated skinned binary glTF 2.0 (.glb) container.

    A caller-supplied `mesh_data` is validated as in `to_animated_gltf`.
    """
    doc = to_animated_gltf(
        clip, mesh_data=mesh_data, template=template, name=name, clip_name=clip_name,
        softbody_result=softbody_result, softbody_basis=softbody_basis,
    )
    return mesh.pack_glb(doc)


def export_bvh_3d(
    clip: dict,
    *,
    template: Optional[dict] = None,
    root_name: str = "pelvis",
) -> str:
    """Export a multi-frame 3D SMPL-24 clip as standard Biovision Hierarchy (.bvh).

    Uses SMPL right-handed Y-up metric offsets (in metres) and ZXY Euler
    rotation channels on all 24 joints across all frames.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `clip` is a clip dict as produced by `fit_sequence`, checked with
    `validate_clip_dict`.
    """
    validate_clip_dict(clip)
    frames = clip["frames"]
    betas = clip["betas"]
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    children: Dict[int, List[int]] = {i: [] for i in range(smpl.NUM_JOINTS)}
    for i, p in enumerate(smpl.SMPL_PARENTS):
        if p >= 0:
            children[p].append(i)

    lines: List[str] = ["HIERARCHY"]
    dfs_order: List[int] = []

    def _emit(j: int, depth_lvl: int) -> None:
        dfs_order.append(j)
        indent = "\t" * depth_lvl
        p = smpl.SMPL_PARENTS[j]
        if p < 0:
            lines.append(f"{indent}ROOT {root_name}")
            ox, oy, oz = rest[j]
        else:
            lines.append(f"{indent}JOINT {smpl.SMPL_JOINTS[j]}")
            ox = rest[j][0] - rest[p][0]
            oy = rest[j][1] - rest[p][1]
            oz = rest[j][2] - rest[p][2]
        lines.append(f"{indent}{{")
        lines.append(f"{indent}\tOFFSET {ox:.5f} {oy:.5f} {oz:.5f}")
        if p < 0:
            lines.append(
                f"{indent}\tCHANNELS 6 Xposition Yposition Zposition "
                f"Zrotation Xrotation Yrotation"
            )
        else:
            lines.append(f"{indent}\tCHANNELS 3 Zrotation Xrotation Yrotation")
        if children[j]:
            for ch in children[j]:
                _emit(ch, depth_lvl + 1)
        else:
            # Leaf End Site with small outward tip offset so importers keep bone direction
            ex = (ox * 0.25) if p >= 0 else 0.0
            ey = (oy * 0.25) if p >= 0 else 0.05
            ez = (oz * 0.25) if p >= 0 else 0.0
            if abs(ex) + abs(ey) + abs(ez) < 1e-4:
                ey = 0.05
            lines.append(f"{indent}\tEnd Site")
            lines.append(f"{indent}\t{{")
            lines.append(f"{indent}\t\tOFFSET {ex:.5f} {ey:.5f} {ez:.5f}")
            lines.append(f"{indent}\t}}")
        lines.append(f"{indent}}}")

    _emit(0, 0)

    lines.append("MOTION")
    lines.append(f"Frames: {len(frames)}")
    lines.append(f"Frame Time: {1.0 / float(clip['fps']):.6f}")

    for f in frames:
        thetas = f["thetas"]
        tr = f["transl"]
        row: List[str] = []
        for j in dfs_order:
            if j == 0:
                row.append(f"{rest[0][0] + tr[0]:.5f}")
                row.append(f"{rest[0][1] + tr[1]:.5f}")
                row.append(f"{rest[0][2] + tr[2]:.5f}")
            aa = (thetas[3 * j], thetas[3 * j + 1], thetas[3 * j + 2])
            rz, rx, ry = rotmat_to_euler_zxy_deg(smpl.rodrigues(aa))
            row.append(f"{rz:.4f}")
            row.append(f"{rx:.4f}")
            row.append(f"{ry:.4f}")
        lines.append(" ".join(row))

    return "\n".join(lines) + "\n"


def bvh_3d_report(clip: dict) -> dict:
    """JSON provenance sidecar for a multi-frame 3D BVH export.

    `clip` is a clip dict as produced by `fit_sequence`, checked with
    `validate_clip_dict` — the report copies its provenance keys
    verbatim, so a clip whose `n_frames` disagrees with its frame list
    would otherwise publish the disagreement as provenance.
    """
    validate_clip_dict(clip)
    return {
        "schema": "slice.smpl.bvh3d.report/1.0",
        "state": PREDICTED,
        "basis": clip["basis"],
        "fps": clip["fps"],
        "n_frames": clip["n_frames"],
        "duration_s": clip["duration_s"],
        "betas": clip["betas"],
        "mean_fit_error_m": clip["mean_fit_error_m"],
        "joints": list(smpl.SMPL_JOINTS),
        "coordinate_system": "SMPL right-handed Y-up metres (Blender BVH import: axis_forward='-Z', axis_up='Y')",
    }
