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


def fit_sequence(
    skeletons: Sequence[Skeleton],
    *,
    fps: float = 24.0,
    smooth_window: int = 3,
    template: Optional[dict] = None,
    model: Optional[str] = None,
    iterations: int = 10,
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

    return {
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


def to_animated_gltf(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedBody",
    clip_name: str = "SliceMotion",
) -> dict:
    """Build a self-contained animated skinned glTF 2.0 document with `animations[0]`."""
    frames = clip["frames"]
    if not frames:
        raise ValueError("clip contains no frames")
    betas = clip["betas"]
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    doc = mesh.to_skinned_gltf(
        clip["first_fit"],
        mesh=mesh_data,
        template=template,
        name=name,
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

    doc["animations"] = [{
        "name": clip_name,
        "channels": channels,
        "samplers": samplers,
        "extras": {
            "state": PREDICTED,
            "fps": clip["fps"],
            "n_frames": clip["n_frames"],
            "basis": clip["basis"],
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
) -> str:
    """Animated skinned glTF 2.0 JSON string."""
    doc = to_animated_gltf(
        clip, mesh_data=mesh_data, template=template, name=name, clip_name=clip_name,
    )
    return json.dumps(doc, indent=2)


def export_animated_glb(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedBody",
    clip_name: str = "SliceMotion",
) -> bytes:
    """Animated skinned binary glTF 2.0 (.glb) container."""
    doc = to_animated_gltf(
        clip, mesh_data=mesh_data, template=template, name=name, clip_name=clip_name,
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
    """
    frames = clip["frames"]
    if not frames:
        raise ValueError("clip contains no frames")
    betas = clip["betas"]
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
    """JSON provenance sidecar for a multi-frame 3D BVH export."""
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
