"""Parametric 3D human mesh, Linear Blend Skinning (LBS), and glTF 2.0 / OBJ export.

Builds a watertight, manifold-topology articulated human mesh aligned to
the SMPL-24 skeleton (`slice.smpl`), assigns smooth 4-bone Linear Blend
Skinning weights (`JOINTS_0` / `WEIGHTS_0`) to every vertex, deforms the
mesh via LBS, and exports:

- Self-contained **skinned glTF 2.0** (`to_skinned_gltf` / `export_skinned_gltf`)
  with embedded base64 binary buffer, `POSITION`, `NORMAL`, `JOINTS_0`,
  `WEIGHTS_0`, `indices`, `skins[0]` (column-major `inverseBindMatrices`),
  and posed joint hierarchy with unit quaternions.
- Posed **Wavefront OBJ** (`export_obj`) with vertices, smooth normals,
  and anatomical part groups.
- External SMPL mesh asset hook (`load_mesh_template`) for plugging in
  official 6890-vertex SMPL meshes without modifying Slice.

Honesty contract: the generated body surface is a parametric anatomical
mannequin inferred from 2D/3D pose parameters (`state = "predicted"`),
not a scanned reconstruction of the subject.
"""

from __future__ import annotations

import base64
import json
import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from . import smpl
from .skeleton import PREDICTED, Skeleton

Vec3 = Tuple[float, float, float]
Face = Tuple[int, int, int]
Joint4 = Tuple[int, int, int, int]
Weight4 = Tuple[float, float, float, float]


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vscale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vnorm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vunit(a: Vec3) -> Vec3:
    n = _vnorm(a)
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _orthonormal_frame(axis: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    """Return right-handed (u, v, w) where w is the normalized bone axis."""
    w = _vunit(axis)
    # Pick a reference vector not parallel to w, preferring +Z for sagittal depth
    ref = (0.0, 0.0, 1.0) if abs(w[2]) < 0.85 else (1.0, 0.0, 0.0)
    u = _vunit(_vcross(w, ref))
    v = _vunit(_vcross(w, u))
    return u, v, w


def _compute_normals(vertices: Sequence[Vec3], faces: Sequence[Face]) -> List[Vec3]:
    """Area-weighted smooth outward vertex normals."""
    acc = [[0.0, 0.0, 0.0] for _ in range(len(vertices))]
    for i0, i1, i2 in faces:
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        n = _vcross(_vsub(v1, v0), _vsub(v2, v0))
        for idx in (i0, i1, i2):
            acc[idx][0] += n[0]
            acc[idx][1] += n[1]
            acc[idx][2] += n[2]
    return [_vunit((a[0], a[1], a[2])) for a in acc]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _add_tapered_capsule(
    verts: List[Vec3],
    faces: List[Face],
    j_idx: List[Joint4],
    j_wts: List[Weight4],
    part_faces: Dict[str, List[int]],
    part_name: str,
    p0: Vec3,
    p1: Vec3,
    r0_u: float,
    r0_v: float,
    r1_u: float,
    r1_v: float,
    joint0: int,
    joint1: int,
    *,
    radial_segments: int = 10,
    rings: int = 4,
) -> None:
    """Append a closed, outward-facing tapered elliptical capsule between p0 and p1."""
    axis = _vsub(p1, p0)
    length = _vnorm(axis)
    if length < 1e-5:
        return
    u, v, w = _orthonormal_frame(axis)
    base_v = len(verts)
    part_list = part_faces.setdefault(part_name, [])

    # Bottom cap pole
    cap0 = _vsub(p0, _vscale(w, min(r0_u, r0_v) * 0.45))
    verts.append(cap0)
    j_idx.append((joint0, joint1, 0, 0))
    j_wts.append((1.0, 0.0, 0.0, 0.0))

    # Intermediate rings (including endpoints t=0 and t=1)
    n_rings = rings + 1
    for r_i in range(n_rings):
        t = r_i / float(rings)
        center = _vadd(p0, _vscale(axis, t))
        ru = r0_u * (1.0 - t) + r1_u * t
        rv = r0_v * (1.0 - t) + r1_v * t
        w1 = _smoothstep(t)
        w0 = 1.0 - w1
        for s_i in range(radial_segments):
            ang = 2.0 * math.pi * s_i / radial_segments
            ca, sa = math.cos(ang), math.sin(ang)
            pt = _vadd(
                center,
                _vadd(_vscale(u, ru * ca), _vscale(v, rv * sa)),
            )
            verts.append(pt)
            j_idx.append((joint0, joint1, 0, 0))
            j_wts.append((round(w0, 6), round(w1, 6), 0.0, 0.0))

    # Top cap pole
    cap1_idx = len(verts)
    cap1 = _vadd(p1, _vscale(w, min(r1_u, r1_v) * 0.45))
    verts.append(cap1)
    j_idx.append((joint0, joint1, 0, 0))
    j_wts.append((0.0, 1.0, 0.0, 0.0))

    # Bottom fan (outward normal points along -w)
    ring0 = base_v + 1
    for s_i in range(radial_segments):
        nxt = (s_i + 1) % radial_segments
        f_idx = len(faces)
        faces.append((base_v, ring0 + nxt, ring0 + s_i))
        part_list.append(f_idx)

    # Side quads split into two CCW triangles
    for r_i in range(rings):
        row_a = ring0 + r_i * radial_segments
        row_b = row_a + radial_segments
        for s_i in range(radial_segments):
            nxt = (s_i + 1) % radial_segments
            a0, a1 = row_a + s_i, row_a + nxt
            b0, b1 = row_b + s_i, row_b + nxt
            f1 = len(faces)
            faces.append((a0, a1, b1))
            part_list.append(f1)
            f2 = len(faces)
            faces.append((a0, b1, b0))
            part_list.append(f2)

    # Top fan (outward normal points along +w)
    last_ring = ring0 + rings * radial_segments
    for s_i in range(radial_segments):
        nxt = (s_i + 1) % radial_segments
        f_idx = len(faces)
        faces.append((cap1_idx, last_ring + s_i, last_ring + nxt))
        part_list.append(f_idx)


def _add_ellipsoid(
    verts: List[Vec3],
    faces: List[Face],
    j_idx: List[Joint4],
    j_wts: List[Weight4],
    part_faces: Dict[str, List[int]],
    part_name: str,
    center: Vec3,
    rx: float,
    ry: float,
    rz: float,
    joint_main: int,
    joint_base: int,
    *,
    radial_segments: int = 12,
    stacks: int = 6,
) -> None:
    """Append a closed UV-ellipsoid (used for the head)."""
    base_v = len(verts)
    part_list = part_faces.setdefault(part_name, [])

    # Bottom pole
    verts.append((center[0], center[1] - ry, center[2]))
    j_idx.append((joint_main, joint_base, 0, 0))
    j_wts.append((0.75, 0.25, 0.0, 0.0))

    # Latitude rings
    for st in range(1, stacks):
        phi = -0.5 * math.pi + math.pi * st / stacks
        cphi, sphi = math.cos(phi), math.sin(phi)
        w_base = max(0.0, 0.25 * (1.0 - (st / float(stacks)) * 2.0))
        w_main = 1.0 - w_base
        for s_i in range(radial_segments):
            theta = 2.0 * math.pi * s_i / radial_segments
            pt = (
                center[0] + rx * cphi * math.cos(theta),
                center[1] + ry * sphi,
                center[2] + rz * cphi * math.sin(theta),
            )
            verts.append(pt)
            j_idx.append((joint_main, joint_base, 0, 0))
            j_wts.append((round(w_main, 6), round(w_base, 6), 0.0, 0.0))

    # Top pole
    top_idx = len(verts)
    verts.append((center[0], center[1] + ry, center[2]))
    j_idx.append((joint_main, joint_base, 0, 0))
    j_wts.append((1.0, 0.0, 0.0, 0.0))

    ring0 = base_v + 1
    for s_i in range(radial_segments):
        nxt = (s_i + 1) % radial_segments
        part_list.append(len(faces))
        faces.append((base_v, ring0 + s_i, ring0 + nxt))

    for st in range(stacks - 2):
        row_a = ring0 + st * radial_segments
        row_b = row_a + radial_segments
        for s_i in range(radial_segments):
            nxt = (s_i + 1) % radial_segments
            a0, a1 = row_a + s_i, row_a + nxt
            b0, b1 = row_b + s_i, row_b + nxt
            part_list.append(len(faces))
            faces.append((a0, b1, a1))
            part_list.append(len(faces))
            faces.append((a0, b0, b1))

    last_ring = ring0 + (stacks - 2) * radial_segments
    for s_i in range(radial_segments):
        nxt = (s_i + 1) % radial_segments
        part_list.append(len(faces))
        faces.append((top_idx, last_ring + nxt, last_ring + s_i))


def build_mesh(
    betas: Sequence[float] = (0.0,) * smpl.NUM_BETAS,
    *,
    template: Optional[dict] = None,
    radial_segments: int = 10,
    rings: int = 3,
) -> dict:
    """Build a rest-pose parametric SMPL-24 skinned human mesh.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`; a caller-supplied one is checked with
    `smpl.validate_template_dict` before use.
    """
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    b0 = float(betas[0]) if len(betas) > 0 else 0.0
    b1 = float(betas[1]) if len(betas) > 1 else 0.0
    # Positive, bounded radial scale factors
    s_scale = max(0.55, min(1.60, 1.0 + 0.08 * b0))
    s_build = max(0.65, min(1.50, 1.0 + 0.10 * b1))
    r_lat = s_scale * s_build
    r_sag = s_scale * (0.5 + 0.5 * s_build)

    verts: List[Vec3] = []
    faces: List[Face] = []
    j_idx: List[Joint4] = []
    j_wts: List[Weight4] = []
    part_faces: Dict[str, List[int]] = {}

    # Articulated anatomical segments: (name, j0, j1, r0_u, r0_v, r1_u, r1_v)
    segments = [
        # Torso & neck (u = lateral X, v = sagittal Z)
        ("pelvis",      0,  3, 0.155 * r_lat, 0.105 * r_sag, 0.135 * r_lat, 0.095 * r_sag),
        ("abdomen",     3,  6, 0.135 * r_lat, 0.095 * r_sag, 0.150 * r_lat, 0.105 * r_sag),
        ("chest",       6,  9, 0.150 * r_lat, 0.105 * r_sag, 0.165 * r_lat, 0.105 * r_sag),
        ("neck",        9, 12, 0.068 * r_lat, 0.062 * r_sag, 0.056 * r_lat, 0.054 * r_sag),
        ("neck_upper", 12, 15, 0.056 * r_lat, 0.054 * r_sag, 0.050 * r_lat, 0.050 * r_sag),
        # Collars & arms
        ("collar_l",   13, 16, 0.055 * r_lat, 0.055 * r_sag, 0.052 * r_lat, 0.052 * r_sag),
        ("collar_r",   14, 17, 0.055 * r_lat, 0.055 * r_sag, 0.052 * r_lat, 0.052 * r_sag),
        ("upper_arm_l",16, 18, 0.050 * r_lat, 0.048 * r_sag, 0.040 * r_lat, 0.040 * r_sag),
        ("upper_arm_r",17, 19, 0.050 * r_lat, 0.048 * r_sag, 0.040 * r_lat, 0.040 * r_sag),
        ("forearm_l",  18, 20, 0.039 * r_lat, 0.039 * r_sag, 0.029 * r_lat, 0.026 * r_sag),
        ("forearm_r",  19, 21, 0.039 * r_lat, 0.039 * r_sag, 0.029 * r_lat, 0.026 * r_sag),
        ("hand_l",     20, 22, 0.032 * r_lat, 0.018 * r_sag, 0.026 * r_lat, 0.014 * r_sag),
        ("hand_r",     21, 23, 0.032 * r_lat, 0.018 * r_sag, 0.026 * r_lat, 0.014 * r_sag),
        # Legs & feet
        ("thigh_l",     1,  4, 0.082 * r_lat, 0.082 * r_sag, 0.058 * r_lat, 0.058 * r_sag),
        ("thigh_r",     2,  5, 0.082 * r_lat, 0.082 * r_sag, 0.058 * r_lat, 0.058 * r_sag),
        ("shin_l",      4,  7, 0.056 * r_lat, 0.056 * r_sag, 0.038 * r_lat, 0.038 * r_sag),
        ("shin_r",      5,  8, 0.056 * r_lat, 0.056 * r_sag, 0.038 * r_lat, 0.038 * r_sag),
        ("foot_l",      7, 10, 0.040 * r_lat, 0.034 * r_sag, 0.036 * r_lat, 0.020 * r_sag),
        ("foot_r",      8, 11, 0.040 * r_lat, 0.034 * r_sag, 0.036 * r_lat, 0.020 * r_sag),
    ]

    for name, j0, j1, r0u, r0v, r1u, r1v in segments:
        _add_tapered_capsule(
            verts, faces, j_idx, j_wts, part_faces, name,
            rest[j0], rest[j1], r0u, r0v, r1u, r1v, j0, j1,
            radial_segments=radial_segments, rings=rings,
        )

    # Smooth joint-cap spheres at major articulation joints so 90-deg limb
    # bends (e.g. arms lowered from T-pose, bent knees/elbows) stay rounded.
    joint_caps = [
        ("shoulder_cap_l", 16, 13, 0.055 * r_lat),
        ("shoulder_cap_r", 17, 14, 0.055 * r_lat),
        ("elbow_cap_l",    18, 16, 0.042 * r_lat),
        ("elbow_cap_r",    19, 17, 0.042 * r_lat),
        ("hip_cap_l",       1,  0, 0.084 * r_lat),
        ("hip_cap_r",       2,  0, 0.084 * r_lat),
        ("knee_cap_l",      4,  1, 0.059 * r_lat),
        ("knee_cap_r",      5,  2, 0.059 * r_lat),
    ]
    for name, j_main, j_parent, rad in joint_caps:
        _add_ellipsoid(
            verts, faces, j_idx, j_wts, part_faces, name,
            rest[j_main], rad, rad, rad, j_main, j_parent,
            radial_segments=max(8, radial_segments), stacks=4,
        )

    # Head ellipsoid centered slightly above the SMPL head joint
    head_c = (rest[15][0], rest[15][1] + 0.035 * s_scale, rest[15][2])
    _add_ellipsoid(
        verts, faces, j_idx, j_wts, part_faces, "head",
        head_c, 0.082 * s_scale, 0.108 * s_scale, 0.095 * s_scale,
        15, 12, radial_segments=max(radial_segments, 10), stacks=6,
    )

    normals = _compute_normals(verts, faces)
    return {
        "vertices": verts,
        "normals": normals,
        "faces": faces,
        "joints_0": j_idx,
        "weights_0": j_wts,
        "part_faces": part_faces,
        "betas": [round(float(b), 5) for b in betas],
        "state": PREDICTED,
        "basis": "parametric SMPL-24 articulated mannequin mesh with 4-bone LBS weights",
    }


def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Largest finite float32 value. Every product output that carries mesh
# template float fields (vertices / normals / weights_0 / betas) stores
# them as float32 (glTF FLOAT accessors packed with struct.pack("<f")),
# so a finite double outside this range loads fine but can never be
# written back out -- packing raises OverflowError at export time.
# Rejecting it at load keeps the invariant "whatever loads, exports"
# and matches struct.pack, which accepts |x| <= _FLOAT32_MAX exactly.
_FLOAT32_MAX = 3.4028234663852886e38  # (2 - 2**-23) * 2**127


def _is_float32_number(value: object) -> bool:
    return _is_finite_number(value) and abs(value) <= _FLOAT32_MAX


def _json_float_tuple(value: object, count: int, label: str) -> tuple:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"{label} must be a {count}-element list of finite numbers")
    if any(not _is_finite_number(c) for c in value):
        raise ValueError(f"{label} must contain only finite numbers")
    if any(not _is_float32_number(c) for c in value):
        raise ValueError(f"{label} must contain only numbers within the float32 range")
    return tuple(float(c) for c in value)


def _json_int_tuple(value: object, count: int, label: str) -> tuple:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"{label} must be a {count}-element list of finite numbers")
    if any(not _is_finite_number(c) for c in value):
        raise ValueError(f"{label} must contain only finite numbers")
    if any(
        not isinstance(c, int) and not (isinstance(c, float) and c.is_integer())
        for c in value
    ):
        raise ValueError(f"{label} must contain only integer values")
    return tuple(int(c) for c in value)


def _json_float_list(value: object, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"'{label}' must be a list of finite numbers")
    if any(not _is_finite_number(c) for c in value):
        raise ValueError(f"'{label}' must contain only finite numbers")
    if any(not _is_float32_number(c) for c in value):
        raise ValueError(f"'{label}' must contain only numbers within the float32 range")
    return [float(c) for c in value]


def _json_part_faces(value: object, face_count: int) -> Dict[str, List[int]]:
    if not isinstance(value, dict):
        raise ValueError("'part_faces' must be an object")
    normalized = {}
    for part, face_indices in value.items():
        if not isinstance(part, str):
            raise ValueError("'part_faces' keys must be strings")
        label = f"part_faces[{part}]"
        if not isinstance(face_indices, list):
            raise ValueError(f"'{label}' must be a list")
        normalized_indices = []
        for i, index in enumerate(face_indices):
            item_label = f"{label}[{i}]"
            if not _is_finite_number(index) or (
                not isinstance(index, int)
                and not (isinstance(index, float) and index.is_integer())
            ):
                raise ValueError(f"'{item_label}' must be an integer face index")
            idx = int(index)
            if idx < 0 or idx >= face_count:
                raise ValueError(f"'{item_label}' must satisfy 0 <= index < len(faces)")
            normalized_indices.append(idx)
        normalized[part] = normalized_indices
    # part_faces is a partition of the faces, not a loose tagging:
    # build_mesh assigns every face it creates to exactly one part, and
    # the fallback for a missing 'part_faces' key is full coverage under
    # "body". The OBJ exporter trusts the mapping completely — it emits
    # exactly the listed faces, grouped by part — so a face no part lists
    # would silently vanish from the OBJ while the glTF exporter (which
    # ignores part_faces) still writes it, and a face listed twice, in
    # one part or across parts, would be emitted as duplicated geometry.
    # Which part an unlisted or doubly listed face belongs to is not
    # recoverable, so — like a repeated-index face — this is a malformed
    # template, not something to repair. Empty parts stay accepted: they
    # emit an empty OBJ group and nothing else.
    assigned: Dict[int, str] = {}
    for part, face_indices in normalized.items():
        for idx in face_indices:
            if idx in assigned:
                raise ValueError(
                    f"'part_faces[{part}]' lists face {idx} which is already "
                    f"assigned to part '{assigned[idx]}'"
                )
            assigned[idx] = part
    if len(assigned) != face_count:
        unassigned = next(i for i in range(face_count) if i not in assigned)
        raise ValueError(
            f"'part_faces' must assign every face to a part "
            f"(face {unassigned} is not assigned to any part)"
        )
    return normalized


def _required_list(raw: dict, key: str) -> list:
    if key not in raw:
        raise ValueError(f"missing required key '{key}'")
    value = raw[key]
    if not isinstance(value, list):
        raise ValueError(f"'{key}' must be a list")
    return value


def load_mesh_template(path: str) -> dict:
    """Load an external SMPL skinned mesh JSON (`vertices`, `faces`,
    `joints_0`, `weights_0`, optional `normals`)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("mesh template root must be a JSON object")
    vertex_rows = _required_list(raw, "vertices")
    face_rows = _required_list(raw, "faces")
    joint_rows = _required_list(raw, "joints_0")
    weight_rows = _required_list(raw, "weights_0")

    verts = [
        _json_float_tuple(v, 3, f"vertices[{i}]")
        for i, v in enumerate(vertex_rows)
    ]
    faces = [
        _json_int_tuple(f_, 3, f"faces[{i}]")
        for i, f_ in enumerate(face_rows)
    ]
    j0 = [
        _json_int_tuple(j, 4, f"joints_0[{i}]")
        for i, j in enumerate(joint_rows)
    ]
    w0 = []
    for i, w in enumerate(weight_rows):
        weights = _json_float_tuple(w, 4, f"weights_0[{i}]")
        # A negative weight is not a skinning weight. build_mesh only
        # ever emits convex blends — smoothstep capsule weights and the
        # ellipsoid's clamped base weight, all within [0, 1] — and the
        # glTF WEIGHTS_0 model is convex too: its normalized integer
        # encodings cannot even represent a negative value. No consumer
        # gives one a meaning beyond raw algebra, and they diverge on
        # it: skin_mesh extrapolates without bound (weights (1001,
        # -1000) displace a vertex ~1000x the joints' relative motion),
        # rest_space_deltas inverts a rotation blend the negative term
        # can make ill-conditioned (a 1 cm world delta measured crushed
        # to ~0.1 mm in rest space), and the soft-body extremity sum is
        # skewed before its clamp. There is no unambiguous repair
        # either — clamping the negative term to zero would silently
        # change the deformation, the same reason a non-partition
        # part_faces is rejected rather than repaired. Unlike a
        # duplicate joints_0 slot, which every consumer reduces exactly
        # to its merged weight, a negative weight is therefore a
        # malformed template. (Before this guard, a positive-sum row
        # passed through — a small-sum row was even amplified by the
        # normalization, (0.5, -0.25) loading as (2, -1) — and a
        # non-positive-sum row was silently replaced wholesale,
        # discarding a meaningful positive component along with the
        # negative one.)
        if any(c < 0.0 for c in weights):
            raise ValueError(
                f"'weights_0[{i}]' must contain only non-negative weights"
            )
        s = sum(weights)
        if s <= 0:
            # Only reachable for the all-zero row now that negatives are
            # rejected: an unpainted vertex, bound wholly to its first
            # joint slot.
            w0.append((1.0, 0.0, 0.0, 0.0))
        else:
            w0.append(tuple(c / s for c in weights))
    if len(j0) != len(verts) or len(w0) != len(verts):
        raise ValueError("joints_0 and weights_0 must match vertices length")
    for face_i, face in enumerate(faces):
        # A face with a repeated index is not a triangle. build_mesh only
        # ever emits faces with three distinct indices, and consumers rely
        # on that: the soft-body solver counts each undirected edge's uses
        # to decide watertightness, and a repeated-index face adds two uses
        # to a single edge, flipping a closed mesh to "open" and silently
        # disabling volume preservation. Dropping the face instead would
        # renumber every later face and break the part_faces mapping, so —
        # like an out-of-range index just below — this is a malformed
        # template, not something to repair. Zero-area faces with three
        # distinct indices (collinear points, duplicate coordinates) stay
        # accepted: they occur in real data through float32 rounding,
        # contribute nothing to normals or volume, and rasterize to
        # nothing on export.
        if len(set(face)) != 3:
            raise ValueError(
                f"'faces[{face_i}]' must have three distinct vertex indices"
            )
        for corner_i, index in enumerate(face):
            if index < 0 or index >= len(verts):
                raise ValueError(
                    f"'faces[{face_i}][{corner_i}]' must satisfy 0 <= index < len(vertices)"
                )
    for vertex_i, joints in enumerate(j0):
        for slot_i, index in enumerate(joints):
            if index < 0 or index >= smpl.NUM_JOINTS:
                raise ValueError(
                    f"'joints_0[{vertex_i}][{slot_i}]' must satisfy 0 <= index < smpl.NUM_JOINTS"
                )
    if "normals" in raw:
        normal_rows = raw["normals"]
        if not isinstance(normal_rows, list):
            raise ValueError("'normals' must be a list")
        normals = [
            _json_float_tuple(n, 3, f"normals[{i}]")
            for i, n in enumerate(normal_rows)
        ]
        if len(normals) != len(verts):
            raise ValueError("'normals' length must match vertices length")
        # Mesh normals are unit vectors everywhere else in the product:
        # _compute_normals emits _vunit output and the glTF / OBJ exporters
        # write mesh["normals"] verbatim into formats whose consumers
        # assume unit length. A stored zero or non-unit normal would
        # otherwise flow into the export unchanged (a zero normal has no
        # shading direction at all), so repair at load like weights_0
        # above: _vunit rescales to unit length and maps a degenerate
        # (near-)zero vector to the same (0, 1, 0) fallback _compute_normals
        # uses for zero-area accumulations.
        normals = [_vunit(n) for n in normals]
    else:
        normals = _compute_normals(verts, faces)
    if "betas" in raw:
        betas = _json_float_list(raw["betas"], "betas")
    else:
        betas = [0.0] * smpl.NUM_BETAS
    if "part_faces" in raw:
        part_faces = _json_part_faces(raw["part_faces"], len(faces))
    else:
        part_faces = {"body": list(range(len(faces)))}
    return {
        "vertices": verts,
        "normals": normals,
        "faces": faces,
        "joints_0": j0,
        "weights_0": w0,
        "part_faces": part_faces,
        "betas": betas,
        "state": PREDICTED,
        "basis": f"external SMPL mesh template ({raw.get('name', path)})",
    }


def _mesh_index(value: object) -> Optional[int]:
    """An int-valued mesh index, or None: bools and non-integral values
    are not indices (an integral float is, mirroring the loader)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _mesh_number(value: object) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def validate_mesh_dict(mesh: dict) -> None:
    """Check a caller-supplied mesh dict against the invariants the
    pass-through consumers assume, raising ValueError on any violation.

    `build_mesh` guarantees these invariants by construction and
    `load_mesh_template` enforces them at the JSON boundary, so a mesh
    from either producer always passes (their weight rows sum to 1 and
    their normals are unit length to within float rounding). The entry
    points that accept a prebuilt mesh instead of deriving one —
    `to_skinned_gltf`, `export_obj`, and the soft-body simulators, via
    their `mesh=` / `mesh_data=` parameters — call this first, because
    the consumers themselves do not defend against a malformed dict and
    mostly fail *silently* on one: the glTF exporter packs `joints_0` /
    `weights_0` / indices verbatim (an out-of-range joint, a negative
    weight, or a non-unit normal lands in the file unchanged), a length
    mismatch between `vertices` and `joints_0` desynchronizes the
    accessor counts, the OBJ exporter emits exactly the faces
    `part_faces` lists (an unlisted face vanishes, a doubly listed one
    duplicates), a repeated-index face flips the soft-body solver's
    watertightness test and silently disables volume preservation, and
    in `skin_mesh` a negative joint index wraps to the last joint while
    a weight row that does not sum to 1 rescales the blend (an all-zero
    row collapses its vertex to the origin). Each check below mirrors a
    rejection `load_mesh_template` already makes for the same class, so
    the pass-through boundary rejects what the load boundary rejects;
    nothing is repaired and the dict is not mutated.
    """
    if not isinstance(mesh, dict):
        raise ValueError(
            "mesh must be a dict as produced by build_mesh / load_mesh_template"
        )
    for key in ("vertices", "faces", "joints_0", "weights_0"):
        if key not in mesh:
            raise ValueError(f"mesh is missing required key '{key}'")
        if not isinstance(mesh[key], (list, tuple)):
            raise ValueError(f"mesh '{key}' must be a list")

    verts = mesh["vertices"]
    faces = mesh["faces"]
    j0 = mesh["joints_0"]
    w0 = mesh["weights_0"]
    if len(j0) != len(verts) or len(w0) != len(verts):
        raise ValueError("joints_0 and weights_0 must match vertices length")

    for i, v in enumerate(verts):
        if not isinstance(v, (list, tuple)) or len(v) != 3 or any(
            _mesh_number(c) is None for c in v
        ):
            raise ValueError(
                f"'vertices[{i}]' must be a 3-element list of finite numbers"
            )
    for i, joints in enumerate(j0):
        if not isinstance(joints, (list, tuple)) or len(joints) != 4:
            raise ValueError(f"'joints_0[{i}]' must be a 4-element list")
        for slot_i, index in enumerate(joints):
            idx = _mesh_index(index)
            if idx is None or idx < 0 or idx >= smpl.NUM_JOINTS:
                raise ValueError(
                    f"'joints_0[{i}][{slot_i}]' must satisfy "
                    f"0 <= index < smpl.NUM_JOINTS"
                )
    for i, weights in enumerate(w0):
        if not isinstance(weights, (list, tuple)) or len(weights) != 4:
            raise ValueError(f"'weights_0[{i}]' must be a 4-element list")
        row = [_mesh_number(c) for c in weights]
        if any(c is None for c in row):
            raise ValueError(
                f"'weights_0[{i}]' must contain only finite numbers"
            )
        if any(c < 0.0 for c in row):  # type: ignore[operator]
            raise ValueError(
                f"'weights_0[{i}]' must contain only non-negative weights"
            )
        # Unlike the loader, which rescales, a dict handed to the
        # pass-through is presented as a finished mesh: a row that does
        # not sum to 1 is not a convex blend (an all-zero row binds its
        # vertex nowhere, and skin_mesh collapses it to the origin).
        if abs(sum(c for c in row if c is not None) - 1.0) > 1e-6:
            raise ValueError(
                f"'weights_0[{i}]' must be normalized (components sum to 1)"
            )
    for face_i, face in enumerate(faces):
        if not isinstance(face, (list, tuple)) or len(face) != 3:
            raise ValueError(f"'faces[{face_i}]' must be a 3-element list")
        indices = [_mesh_index(c) for c in face]
        if any(idx is None for idx in indices):
            raise ValueError(f"'faces[{face_i}]' must contain only integer indices")
        if len(set(indices)) != 3:
            raise ValueError(
                f"'faces[{face_i}]' must have three distinct vertex indices"
            )
        for corner_i, idx in enumerate(indices):
            if idx is None or idx < 0 or idx >= len(verts):
                raise ValueError(
                    f"'faces[{face_i}][{corner_i}]' must satisfy "
                    f"0 <= index < len(vertices)"
                )
    if "normals" in mesh and mesh["normals"] is not None:
        normals = mesh["normals"]
        if not isinstance(normals, (list, tuple)):
            raise ValueError("'normals' must be a list")
        if len(normals) != len(verts):
            raise ValueError("'normals' length must match vertices length")
        for i, n in enumerate(normals):
            if not isinstance(n, (list, tuple)) or len(n) != 3 or any(
                _mesh_number(c) is None for c in n
            ):
                raise ValueError(
                    f"'normals[{i}]' must be a 3-element list of finite numbers"
                )
            # Exporters write normals verbatim into formats whose
            # consumers assume unit length; the loader repairs stored
            # normals at load, so a finished mesh dict carries unit ones.
            length = math.sqrt(sum(float(c) * float(c) for c in n))
            if abs(length - 1.0) > 1e-6:
                raise ValueError(f"'normals[{i}]' must be unit length")
    part_faces = mesh.get("part_faces")
    if part_faces:
        if not isinstance(part_faces, dict):
            raise ValueError("'part_faces' must be an object")
        assigned: Dict[int, str] = {}
        for part, face_indices in part_faces.items():
            if not isinstance(part, str):
                raise ValueError("'part_faces' keys must be strings")
            if not isinstance(face_indices, (list, tuple)):
                raise ValueError(f"'part_faces[{part}]' must be a list")
            for raw_idx in face_indices:
                idx = _mesh_index(raw_idx)
                if idx is None or idx < 0 or idx >= len(faces):
                    raise ValueError(
                        f"'part_faces[{part}]' must contain only face indices "
                        f"satisfying 0 <= index < len(faces)"
                    )
                if idx in assigned:
                    raise ValueError(
                        f"'part_faces[{part}]' lists face {idx} which is "
                        f"already assigned to part '{assigned[idx]}'"
                    )
                assigned[idx] = part
        if len(assigned) != len(faces):
            unassigned = next(i for i in range(len(faces)) if i not in assigned)
            raise ValueError(
                f"'part_faces' must assign every face to a part "
                f"(face {unassigned} is not assigned to any part)"
            )


def _mat4_mul(A: smpl.Mat4, B: smpl.Mat4) -> smpl.Mat4:
    return tuple(
        tuple(
            A[r][0] * B[0][c]
            + A[r][1] * B[1][c]
            + A[r][2] * B[2][c]
            + A[r][3] * B[3][c]
            for c in range(4)
        )
        for r in range(4)
    )  # type: ignore[return-value]


def skin_mesh(mesh: dict, fk: dict) -> dict:
    """Apply Linear Blend Skinning (LBS) using SMPL forward-kinematics transforms.

    Precondition: `mesh` satisfies the invariants `validate_mesh_dict`
    checks, as produced by `build_mesh` / `load_mesh_template`.
    skin_mesh does not re-check them — it runs per frame on
    already-validated meshes inside the simulation paths — and a
    malformed dict deforms silently here: a negative joint index wraps
    to the last joint, and a weight row that does not sum to 1 rescales
    the blend (an all-zero row collapses its vertex to the origin).
    The entry points that accept a caller-supplied mesh
    (`to_skinned_gltf`, `export_obj`, the soft-body simulators)
    validate it before it reaches this function.
    """
    world_mats = fk["world_transforms"]
    ibms = fk["inv_bind_matrices"]
    skin_mats = [_mat4_mul(world_mats[i], ibms[i]) for i in range(smpl.NUM_JOINTS)]

    verts = mesh["vertices"]
    j_idx = mesh["joints_0"]
    j_wts = mesh["weights_0"]
    posed_verts: List[Vec3] = []

    for v, js, ws in zip(verts, j_idx, j_wts):
        vx, vy, vz = v
        px = py = pz = 0.0
        for ji, wi in zip(js, ws):
            if wi == 0.0:
                continue
            M = skin_mats[ji]
            px += wi * (M[0][0] * vx + M[0][1] * vy + M[0][2] * vz + M[0][3])
            py += wi * (M[1][0] * vx + M[1][1] * vy + M[1][2] * vz + M[1][3])
            pz += wi * (M[2][0] * vx + M[2][1] * vy + M[2][2] * vz + M[2][3])
        posed_verts.append((px, py, pz))

    posed_normals = _compute_normals(posed_verts, mesh["faces"])
    out = dict(mesh)
    out["vertices"] = posed_verts
    out["normals"] = posed_normals
    return out


# ---------------------------------------------------------------------------
# glTF 2.0 Skinned Mesh Export (self-contained base64 data URI)
# ---------------------------------------------------------------------------

def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


MORPH_TARGET_SPECS: Tuple[Tuple[str, int, float], ...] = (
    ("Height", 0, 2.0),
    ("Weight", 1, 2.0),
    ("ShoulderWidth", 2, 2.0),
    ("HipWidth", 3, 2.0),
    ("LimbLength", 4, 2.0),
)


def compute_uvs(vertices: Sequence[Vec3]) -> List[Tuple[float, float]]:
    """Compute seam-free front-orthographic UV coordinates in [0.04, 0.96].

    glTF UV origin (0, 0) is top-left of the texture image, so v increases
    downward from max_y to min_y.
    """
    if not vertices:
        return []
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    uvs: List[Tuple[float, float]] = []
    for x, y, _ in vertices:
        u = 0.04 + 0.92 * ((x - min_x) / span_x)
        v = 0.04 + 0.92 * ((max_y - y) / span_y)
        uvs.append((round(u, 6), round(v, 6)))
    return uvs


def to_skinned_gltf(
    smpl_fit: dict,
    *,
    mesh: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceSkinnedBody",
    texture_png: Optional[bytes] = None,
    include_morph_targets: bool = False,
    extra_morph_targets: Optional[Sequence[dict]] = None,
    softbody_report: Optional[dict] = None,
) -> dict:
    """Build a self-contained skinned glTF 2.0 document dict from an SMPL fit.

    `mesh` is an optional prebuilt rest mesh used instead of deriving
    one from the fit's betas. It must be a mesh dict as produced by
    `build_mesh` or `load_mesh_template` (which also carries the
    `basis` string the document metadata copies); a caller-supplied
    mesh is checked with `validate_mesh_dict` and rejected with
    ValueError when it violates the invariants those producers
    guarantee, because the exporter packs its arrays into the document
    verbatim.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked the same way with
    `smpl.validate_template_dict`.

    `smpl_fit` itself is checked with `smpl.validate_fit_dict`: handed
    a fit dict directly, this exporter otherwise read its keys raw —
    a NaN coefficient propagated through forward kinematics into the
    packed vertex data, a missing key escaped as a bare KeyError, and
    a string `betas` was silently reinterpreted digit by digit.
    """
    smpl.validate_fit_dict(smpl_fit, "smpl_fit")
    betas = smpl_fit["betas"]
    thetas = smpl_fit["thetas"]
    transl = smpl_fit["transl"]
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS

    fk = smpl.forward_kinematics(
        betas, thetas, transl, j_template=j_tpl, j_shapedirs=j_sd
    )
    if mesh is not None:
        validate_mesh_dict(mesh)
    rest_mesh = mesh or build_mesh(betas, template=template)

    verts: Sequence[Vec3] = rest_mesh["vertices"]
    normals: Sequence[Vec3] = rest_mesh["normals"]
    faces: Sequence[Face] = rest_mesh["faces"]
    j0: Sequence[Joint4] = rest_mesh["joints_0"]
    w0: Sequence[Weight4] = rest_mesh["weights_0"]

    buf = bytearray()
    views: List[dict] = []
    accessors: List[dict] = []

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        _pad4(buf)
        offset = len(buf)
        buf.extend(raw)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(views)
        views.append(bv)
        return idx

    # 0: POSITION (VEC3, FLOAT32)
    pos_bytes = bytearray()
    vmin = [float("inf"), float("inf"), float("inf")]
    vmax = [float("-inf"), float("-inf"), float("-inf")]
    for x, y, z in verts:
        pos_bytes.extend(struct.pack("<fff", x, y, z))
        if x < vmin[0]: vmin[0] = x
        if y < vmin[1]: vmin[1] = y
        if z < vmin[2]: vmin[2] = z
        if x > vmax[0]: vmax[0] = x
        if y > vmax[1]: vmax[1] = y
        if z > vmax[2]: vmax[2] = z
    bv_pos = add_view(bytes(pos_bytes), target=34962)  # ARRAY_BUFFER
    acc_pos = len(accessors)
    accessors.append({
        "bufferView": bv_pos,
        "componentType": 5126,  # FLOAT
        "count": len(verts),
        "type": "VEC3",
        "min": [round(vmin[0], 6), round(vmin[1], 6), round(vmin[2], 6)],
        "max": [round(vmax[0], 6), round(vmax[1], 6), round(vmax[2], 6)],
    })

    # 1: NORMAL (VEC3, FLOAT32)
    norm_bytes = bytearray()
    for nx, ny, nz in normals:
        norm_bytes.extend(struct.pack("<fff", nx, ny, nz))
    bv_norm = add_view(bytes(norm_bytes), target=34962)
    acc_norm = len(accessors)
    accessors.append({
        "bufferView": bv_norm,
        "componentType": 5126,
        "count": len(normals),
        "type": "VEC3",
    })

    # 2: JOINTS_0 (VEC4, UNSIGNED_SHORT)
    j_bytes = bytearray()
    for a, b, c, d in j0:
        j_bytes.extend(struct.pack("<HHHH", a, b, c, d))
    bv_j = add_view(bytes(j_bytes), target=34962)
    acc_j = len(accessors)
    accessors.append({
        "bufferView": bv_j,
        "componentType": 5123,  # UNSIGNED_SHORT
        "count": len(j0),
        "type": "VEC4",
    })

    # 3: WEIGHTS_0 (VEC4, FLOAT32)
    w_bytes = bytearray()
    for a, b, c, d in w0:
        w_bytes.extend(struct.pack("<ffff", a, b, c, d))
    bv_w = add_view(bytes(w_bytes), target=34962)
    acc_w = len(accessors)
    accessors.append({
        "bufferView": bv_w,
        "componentType": 5126,
        "count": len(w0),
        "type": "VEC4",
    })

    # 4: indices (SCALAR, UNSIGNED_SHORT or UNSIGNED_INT)
    use_u32 = len(verts) > 65535
    idx_bytes = bytearray()
    fmt = "<III" if use_u32 else "<HHH"
    for i0, i1, i2 in faces:
        idx_bytes.extend(struct.pack(fmt, i0, i1, i2))
    bv_idx = add_view(bytes(idx_bytes), target=34963)  # ELEMENT_ARRAY_BUFFER
    acc_idx = len(accessors)
    accessors.append({
        "bufferView": bv_idx,
        "componentType": 5125 if use_u32 else 5123,
        "count": len(faces) * 3,
        "type": "SCALAR",
    })

    # 5: inverseBindMatrices (MAT4, FLOAT32, column-major per glTF 2.0 spec)
    ibm_bytes = bytearray()
    for M in fk["inv_bind_matrices"]:
        for col in range(4):
            for row in range(4):
                ibm_bytes.extend(struct.pack("<f", M[row][col]))
    bv_ibm = add_view(bytes(ibm_bytes))
    acc_ibm = len(accessors)
    accessors.append({
        "bufferView": bv_ibm,
        "componentType": 5126,
        "count": smpl.NUM_JOINTS,
        "type": "MAT4",
    })

    # 6: TEXCOORD_0 (VEC2, FLOAT32)
    uvs = rest_mesh.get("uvs") or compute_uvs(verts)
    uv_bytes = bytearray()
    for u, v in uvs:
        uv_bytes.extend(struct.pack("<ff", u, v))
    bv_uv = add_view(bytes(uv_bytes), target=34962)
    acc_uv = len(accessors)
    accessors.append({
        "bufferView": bv_uv,
        "componentType": 5126,
        "count": len(uvs),
        "type": "VEC2",
    })

    # Optional: SMPL-beta Morph Targets (glTF targets -> Blender Shape Keys / Unity BlendShapes)
    morph_targets: List[dict] = []
    morph_names: List[str] = []
    morph_initial_weights: List[float] = []
    if include_morph_targets:
        for t_name, b_idx, b_delta in MORPH_TARGET_SPECS:
            if b_idx >= len(betas):
                continue
            alt_betas = list(betas)
            alt_betas[b_idx] = float(alt_betas[b_idx]) + float(b_delta)
            alt_mesh = build_mesh(alt_betas, template=template)
            alt_verts = alt_mesh["vertices"]
            if len(alt_verts) != len(verts):
                continue
            d_bytes = bytearray()
            dmin = [float("inf"), float("inf"), float("inf")]
            dmax = [float("-inf"), float("-inf"), float("-inf")]
            for (x0, y0, z0), (x1, y1, z1) in zip(verts, alt_verts):
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                d_bytes.extend(struct.pack("<fff", dx, dy, dz))
                if dx < dmin[0]: dmin[0] = dx
                if dy < dmin[1]: dmin[1] = dy
                if dz < dmin[2]: dmin[2] = dz
                if dx > dmax[0]: dmax[0] = dx
                if dy > dmax[1]: dmax[1] = dy
                if dz > dmax[2]: dmax[2] = dz
            bv_d = add_view(bytes(d_bytes), target=34962)
            acc_d = len(accessors)
            accessors.append({
                "bufferView": bv_d,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": [round(dmin[0], 6), round(dmin[1], 6), round(dmin[2], 6)],
                "max": [round(dmax[0], 6), round(dmax[1], 6), round(dmax[2], 6)],
            })
            morph_targets.append({"POSITION": acc_d})
            morph_names.append(t_name)
            morph_initial_weights.append(0.0)

    # Optional externally computed morph targets (currently used for neural
    # soft-body deformation). Deltas are in bind/rest space; `weight` is the
    # initial glTF morph weight, so a static soft-body export is visible even
    # before animation.
    if extra_morph_targets:
        for target_index, spec in enumerate(extra_morph_targets):
            deltas = spec.get("deltas")
            if not isinstance(deltas, (list, tuple)) or len(deltas) != len(verts):
                raise ValueError(f"extra morph target {target_index} deltas must match vertices length")
            t_name = str(spec.get("name") or f"ExtraMorph{target_index}")
            d_bytes = bytearray()
            dmin = [float("inf"), float("inf"), float("inf")]
            dmax = [float("-inf"), float("-inf"), float("-inf")]
            for delta in deltas:
                if len(delta) != 3:
                    raise ValueError(f"extra morph target {target_index} delta rows must be 3D")
                dx, dy, dz = (float(delta[0]), float(delta[1]), float(delta[2]))
                if not all(math.isfinite(c) for c in (dx, dy, dz)):
                    raise ValueError(f"extra morph target {target_index} contains non-finite deltas")
                d_bytes.extend(struct.pack("<fff", dx, dy, dz))
                if dx < dmin[0]: dmin[0] = dx
                if dy < dmin[1]: dmin[1] = dy
                if dz < dmin[2]: dmin[2] = dz
                if dx > dmax[0]: dmax[0] = dx
                if dy > dmax[1]: dmax[1] = dy
                if dz > dmax[2]: dmax[2] = dz
            bv_d = add_view(bytes(d_bytes), target=34962)
            acc_d = len(accessors)
            accessors.append({
                "bufferView": bv_d,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": [round(dmin[0], 6), round(dmin[1], 6), round(dmin[2], 6)],
                "max": [round(dmax[0], 6), round(dmax[1], 6), round(dmax[2], 6)],
            })
            morph_targets.append({"POSITION": acc_d})
            morph_names.append(t_name)
            morph_initial_weights.append(max(0.0, min(1.0, float(spec.get("weight", 0.0)))))

    # Optional: embedded PNG texture bufferView
    bv_img: Optional[int] = None
    if texture_png:
        bv_img = add_view(bytes(texture_png))

    _pad4(buf)
    uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(buf)).decode("ascii")

    # Build joint node hierarchy (nodes 0..23)
    children_map: Dict[int, List[int]] = {i: [] for i in range(smpl.NUM_JOINTS)}
    for i, p in enumerate(smpl.SMPL_PARENTS):
        if p >= 0:
            children_map[p].append(i)

    rest = fk["rest_joints"]
    local_rots = fk["local_rotations"]
    joints_meta = smpl_fit.get("joints_3d") or {}

    nodes: List[dict] = []
    for i in range(smpl.NUM_JOINTS):
        j_name = smpl.SMPL_JOINTS[i]
        p = smpl.SMPL_PARENTS[i]
        if p < 0:
            tr = [
                round(rest[i][0] + transl[0], 6),
                round(rest[i][1] + transl[1], 6),
                round(rest[i][2] + transl[2], 6),
            ]
        else:
            tr = [
                round(rest[i][0] - rest[p][0], 6),
                round(rest[i][1] - rest[p][1], 6),
                round(rest[i][2] - rest[p][2], 6),
            ]
        q = smpl.rotmat_to_quat(local_rots[i])
        jm = joints_meta.get(j_name, {})
        node: dict = {
            "name": j_name,
            "translation": tr,
            "rotation": [round(q[0], 6), round(q[1], 6), round(q[2], 6), round(q[3], 6)],
            "extras": {
                "state": PREDICTED,
                "source_state": jm.get("source_state", "prior"),
                "confidence": jm.get("confidence", 0.0),
            },
        }
        if children_map[i]:
            node["children"] = children_map[i]
        nodes.append(node)

    # Node 24: skinned mesh node
    mesh_node_idx = len(nodes)
    nodes.append({
        "name": name,
        "mesh": 0,
        "skin": 0,
        "extras": {
            "state": PREDICTED,
            "model_source": smpl_fit.get("model_source", "slice_neutral_smpl24"),
            "betas": betas,
            "fit_error_m": smpl_fit.get("fit_error_m"),
            "basis": rest_mesh["basis"],
            **({"softbody": softbody_report} if softbody_report else {}),
        },
    })

    material: dict = {
        "name": "SliceTexturedBody" if bv_img is not None else "SliceNeutralBody",
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if bv_img is not None else [0.76, 0.78, 0.82, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.75,
        },
    }
    if bv_img is not None:
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}

    primitive: dict = {
        "attributes": {
            "POSITION": acc_pos,
            "NORMAL": acc_norm,
            "TEXCOORD_0": acc_uv,
            "JOINTS_0": acc_j,
            "WEIGHTS_0": acc_w,
        },
        "indices": acc_idx,
        "material": 0,
    }
    mesh_obj: dict = {
        "name": f"{name}Mesh",
        "primitives": [primitive],
    }
    if morph_targets:
        primitive["targets"] = morph_targets
        mesh_obj["weights"] = list(morph_initial_weights)
        mesh_obj["extras"] = {"targetNames": morph_names}

    doc: dict = {
        "asset": {
            "version": "2.0",
            "generator": "slice",
            "extras": {
                "schema": "slice.smpl.mesh/gltf",
                "state": PREDICTED,
                "basis": smpl_fit.get("basis", rest_mesh["basis"]),
                **({"softbody": softbody_report} if softbody_report else {}),
            },
        },
        "scene": 0,
        "scenes": [{"name": name, "nodes": [0, mesh_node_idx]}],
        "nodes": nodes,
        "materials": [material],
        "meshes": [mesh_obj],
        "skins": [
            {
                "name": "SMPL24Skin",
                "skeleton": 0,
                "joints": list(range(smpl.NUM_JOINTS)),
                "inverseBindMatrices": acc_ibm,
            }
        ],
        "buffers": [{"byteLength": len(buf), "uri": uri}],
        "bufferViews": views,
        "accessors": accessors,
    }
    if bv_img is not None:
        doc["samplers"] = [{
            "magFilter": 9729,
            "minFilter": 9729,
            "wrapS": 33071,
            "wrapT": 33071,
        }]
        doc["images"] = [{
            "bufferView": bv_img,
            "mimeType": "image/png",
            "name": "SliceBakedTexture",
        }]
        doc["textures"] = [{
            "sampler": 0,
            "source": 0,
        }]
    return doc


def export_skinned_gltf(
    smpl_fit: dict,
    *,
    mesh: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceSkinnedBody",
    texture_png: Optional[bytes] = None,
    include_morph_targets: bool = False,
    extra_morph_targets: Optional[Sequence[dict]] = None,
    softbody_report: Optional[dict] = None,
) -> str:
    """Skinned glTF 2.0 document as a JSON string.

    A caller-supplied `mesh` is validated as in `to_skinned_gltf`.
    """
    return json.dumps(
        to_skinned_gltf(
            smpl_fit,
            mesh=mesh,
            template=template,
            name=name,
            texture_png=texture_png,
            include_morph_targets=include_morph_targets,
            extra_morph_targets=extra_morph_targets,
            softbody_report=softbody_report,
        ),
        indent=2,
    )


def pack_glb(doc: dict, bin_data: Optional[bytes] = None) -> bytes:
    """Pack a glTF 2.0 document dict into a spec-compliant binary GLB container.

    If `bin_data` is omitted, extracts the embedded base64 data URI from
    `doc["buffers"][0]["uri"]` and stores it in the GLB BIN chunk.
    """
    doc_copy = json.loads(json.dumps(doc))
    if bin_data is None:
        bufs = doc_copy.get("buffers") or []
        if bufs and isinstance(bufs[0].get("uri"), str):
            uri = bufs[0]["uri"]
            prefix = "data:application/octet-stream;base64,"
            if not uri.startswith(prefix):
                raise ValueError("pack_glb expects embedded base64 buffer URI or explicit bin_data")
            bin_data = base64.b64decode(uri[len(prefix):])
        else:
            bin_data = b""

    if doc_copy.get("buffers"):
        doc_copy["buffers"][0] = {"byteLength": len(bin_data)}

    json_bytes = json.dumps(doc_copy, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    bin_pad = (-len(bin_data)) % 4
    bin_chunk = bin_data + (b"\x00" * bin_pad)

    total_len = 12 + (8 + len(json_chunk)) + (8 + len(bin_chunk) if bin_chunk else 0)
    out = bytearray()
    # GLB header: magic 'glTF', version 2, total byte length
    out.extend(struct.pack("<4sII", b"glTF", 2, total_len))
    # Chunk 0: JSON (0x4E4F534A)
    out.extend(struct.pack("<II", len(json_chunk), 0x4E4F534A))
    out.extend(json_chunk)
    # Chunk 1: BIN (0x004E4942)
    if bin_chunk:
        out.extend(struct.pack("<II", len(bin_chunk), 0x004E4942))
        out.extend(bin_chunk)
    return bytes(out)


def export_skinned_glb(
    smpl_fit: dict,
    *,
    mesh: Optional[dict] = None,
    template: Optional[dict] = None,
    name: str = "SliceSkinnedBody",
    texture_png: Optional[bytes] = None,
    include_morph_targets: bool = False,
    extra_morph_targets: Optional[Sequence[dict]] = None,
    softbody_report: Optional[dict] = None,
) -> bytes:
    """Skinned glTF 2.0 binary (.glb) container for Unity/Blender/web viewers.

    A caller-supplied `mesh` is validated as in `to_skinned_gltf`.
    """
    doc = to_skinned_gltf(
        smpl_fit,
        mesh=mesh,
        template=template,
        name=name,
        texture_png=texture_png,
        include_morph_targets=include_morph_targets,
        extra_morph_targets=extra_morph_targets,
        softbody_report=softbody_report,
    )
    return pack_glb(doc)


def export_obj(
    smpl_fit: dict,
    *,
    mesh: Optional[dict] = None,
    template: Optional[dict] = None,
    posed: bool = True,
    softbody_result: Optional[dict] = None,
) -> str:
    """Export the parametric SMPL-24 mesh as Wavefront OBJ (LBS-posed by default).

    `mesh` is an optional prebuilt rest mesh, under the same contract
    as `to_skinned_gltf`'s: a dict from `build_mesh` or
    `load_mesh_template`, checked with `validate_mesh_dict` when
    caller-supplied. The OBJ writer emits exactly the faces
    `part_faces` lists, so the partition invariant is part of what the
    check enforces.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `softbody_result` is an optional result dict from
    `softbody.simulate_mesh` (or the first frame of a
    `softbody.simulate_clip` result, as `unity` assembles). Its
    `vertices` replace the posed mesh's, so they are checked before
    use: the writer formats them verbatim, and a non-finite component
    would land in the OBJ text as `nan`/`inf` while a string row would
    be silently reinterpreted digit by digit (`"123"` parses as the
    vertex (1, 2, 3) through `float` per character). The `schema` /
    `state` provenance keys the header line copies are likewise
    required up front instead of failing with a bare KeyError.

    `smpl_fit` itself is checked with `smpl.validate_fit_dict`, as in
    `to_skinned_gltf`: a NaN coefficient otherwise landed in the OBJ
    text as `nan`, and a missing key as a bare KeyError.
    """
    smpl.validate_fit_dict(smpl_fit, "smpl_fit")
    betas = smpl_fit["betas"]
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    if mesh is not None:
        validate_mesh_dict(mesh)
    rest_mesh = mesh or build_mesh(betas, template=template)

    if posed:
        fk = smpl.forward_kinematics(
            betas, smpl_fit["thetas"], smpl_fit["transl"],
            j_template=j_tpl, j_shapedirs=j_sd,
        )
        out_mesh = skin_mesh(rest_mesh, fk)
        if softbody_result is not None:
            if not isinstance(softbody_result, dict):
                raise ValueError(
                    "softbody_result must be a dict as produced by "
                    "softbody.simulate_mesh"
                )
            for key in ("schema", "state"):
                if key not in softbody_result:
                    raise ValueError(
                        f"softbody_result is missing required key '{key}'"
                    )
            sb_vertices = softbody_result.get("vertices")
            if not isinstance(sb_vertices, (list, tuple)) or len(sb_vertices) != len(out_mesh["vertices"]):
                raise ValueError("softbody vertices must match mesh vertices length")
            for i, v in enumerate(sb_vertices):
                if not isinstance(v, (list, tuple)) or len(v) != 3 or any(
                    _mesh_number(c) is None for c in v
                ):
                    raise ValueError(
                        f"'softbody vertices[{i}]' must be a 3-element list "
                        "of finite numbers"
                    )
            out_mesh = dict(out_mesh)
            out_mesh["vertices"] = [tuple(map(float, v)) for v in sb_vertices]
            out_mesh["normals"] = _compute_normals(out_mesh["vertices"], out_mesh["faces"])
            out_mesh["basis"] = out_mesh["basis"] + " + neural surrogate soft-body deformation"
    else:
        out_mesh = rest_mesh

    lines: List[str] = [
        "# Slice SMPL-24 parametric mesh",
        f"# state: {PREDICTED}",
        f"# basis: {out_mesh['basis']}",
        *( [f"# softbody: {softbody_result['schema']} {softbody_result['state']}"] if softbody_result is not None and posed else [] ),
        f"# vertices: {len(out_mesh['vertices'])}, faces: {len(out_mesh['faces'])}",
    ]
    for x, y, z in out_mesh["vertices"]:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for nx, ny, nz in out_mesh["normals"]:
        lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    faces = out_mesh["faces"]
    part_faces = out_mesh.get("part_faces") or {"body": list(range(len(faces)))}
    for part, f_indices in part_faces.items():
        lines.append(f"g {part}")
        for fi in f_indices:
            i0, i1, i2 = faces[fi]
            a, b, c = i0 + 1, i1 + 1, i2 + 1
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
    return "\n".join(lines) + "\n"


def from_skeleton(
    skel: Skeleton,
    *,
    model: Optional[str] = None,
    template: Optional[dict] = None,
    mesh: Optional[dict] = None,
) -> Tuple[dict, dict]:
    """Convenience helper: fit SMPL to `skel` and build its skinned glTF dict.

    A caller-supplied `mesh` is validated as in `to_skinned_gltf`, and
    a caller-supplied `template` as in `smpl.fit`.
    """
    fit_res = smpl.fit(skel, model=model, template=template)
    gltf_doc = to_skinned_gltf(fit_res, mesh=mesh, template=template)
    return fit_res, gltf_doc
