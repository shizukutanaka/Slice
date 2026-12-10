"""SMPL-24 parametric body model & θ/β fitting (pure Python stdlib).

Implements the SMPL-24 kinematic tree, Rodrigues forward kinematics,
10-dimensional shape parameters (`betas`), and 72-dimensional axis-angle
pose parameters (`thetas` = 3D `global_orient` + 69D `body_pose`) mapped
exactly to the joint correspondence in `docs/SMPL.md`.

Honesty contract (inherited from `docs/SMPL.md`):
- Slice ships a neutral parametric SMPL-compatible template (`J_TEMPLATE`
  and `J_SHAPEDIRS`) rather than proprietary SMPL `.pkl` weights.
  External SMPL template JSON files can be loaded via `load_template`.
- Every fitted parameter (`betas`, `thetas`, `transl`) and 3D joint
  position is tagged `state = "predicted"`.
- Joints absent from Slice's 19-joint vocabulary (`spine2`,
  `left_collar`, `right_collar`, `left_hand`, `right_hand`) are
  explicitly marked `source_state = "interpolated"` or `"prior"`.
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import depth as depth_mod
from .skeleton import OBSERVED, PREDICTED, Skeleton

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]
Mat4 = Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
]

# Canonical SMPL-24 joint names (indices 0..23, matching docs/SMPL.md).
SMPL_JOINTS: Tuple[str, ...] = (
    "pelvis",          # 0
    "left_hip",        # 1
    "right_hip",       # 2
    "spine1",          # 3
    "left_knee",       # 4
    "right_knee",      # 5
    "spine2",          # 6
    "left_ankle",      # 7
    "right_ankle",     # 8
    "spine3",          # 9
    "left_foot",       # 10
    "right_foot",      # 11
    "neck",            # 12
    "left_collar",     # 13
    "right_collar",    # 14
    "head",            # 15
    "left_shoulder",   # 16
    "right_shoulder",  # 17
    "left_elbow",      # 18
    "right_elbow",     # 19
    "left_wrist",      # 20
    "right_wrist",     # 21
    "left_hand",       # 22
    "right_hand",      # 23
)

SMPL_PARENTS: Tuple[int, ...] = (
    -1,  # 0 pelvis
    0,   # 1 left_hip
    0,   # 2 right_hip
    0,   # 3 spine1
    1,   # 4 left_knee
    2,   # 5 right_knee
    3,   # 6 spine2
    4,   # 7 left_ankle
    5,   # 8 right_ankle
    6,   # 9 spine3
    7,   # 10 left_foot
    8,   # 11 right_foot
    9,   # 12 neck
    9,   # 13 left_collar
    9,   # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
    20,  # 22 left_hand
    21,  # 23 right_hand
)

# Exact Slice -> SMPL index correspondence (see docs/SMPL.md).
SLICE_TO_SMPL: Dict[str, int] = {
    "pelvis": 0,
    "hip_l": 1,
    "hip_r": 2,
    "spine": 3,
    "knee_l": 4,
    "knee_r": 5,
    "ankle_l": 7,
    "ankle_r": 8,
    "chest": 9,
    "foot_l": 10,
    "foot_r": 11,
    "neck": 12,
    "head": 15,
    "shoulder_l": 16,
    "shoulder_r": 17,
    "elbow_l": 18,
    "elbow_r": 19,
    "wrist_l": 20,
    "wrist_r": 21,
}

SMPL_TO_SLICE: Dict[int, str] = {v: k for k, v in SLICE_TO_SMPL.items()}

NUM_JOINTS = 24
NUM_BETAS = 10

# Neutral adult T-pose joint template in metres (pelvis origin, Y-up, +Z front,
# -X image-left / +X image-right matching Slice's _l/_r convention).
J_TEMPLATE: Tuple[Vec3, ...] = (
    (0.000,  0.000, 0.000),  # 0 pelvis
    (-0.095, -0.040, 0.000), # 1 left_hip
    (0.095, -0.040, 0.000),  # 2 right_hip
    (0.000,  0.130, 0.000),  # 3 spine1
    (-0.095, -0.450, 0.000), # 4 left_knee
    (0.095, -0.450, 0.000),  # 5 right_knee
    (0.000,  0.270, 0.000),  # 6 spine2
    (-0.095, -0.840, 0.000), # 7 left_ankle
    (0.095, -0.840, 0.000),  # 8 right_ankle
    (0.000,  0.410, 0.000),  # 9 spine3
    (-0.095, -0.890, 0.120), # 10 left_foot
    (0.095, -0.890, 0.120),  # 11 right_foot
    (0.000,  0.510, 0.000),  # 12 neck
    (-0.085, 0.440, 0.000),  # 13 left_collar
    (0.085,  0.440, 0.000),  # 14 right_collar
    (0.000,  0.640, 0.000),  # 15 head
    (-0.185, 0.430, 0.000),  # 16 left_shoulder
    (0.185,  0.430, 0.000),  # 17 right_shoulder
    (-0.465, 0.430, 0.000),  # 18 left_elbow
    (0.465,  0.430, 0.000),  # 19 right_elbow
    (-0.715, 0.430, 0.000),  # 20 left_wrist
    (0.715,  0.430, 0.000),  # 21 right_wrist
    (-0.805, 0.430, 0.000),  # 22 left_hand
    (0.805,  0.430, 0.000),  # 23 right_hand
)


def _build_default_shapedirs() -> Tuple[Tuple[Vec3, ...], ...]:
    """10 anatomical shape basis directions (10 x 24 x 3, metres per 1σ β).

    β0: overall height/scale
    β1: torso & hip build width
    β2: leg-to-torso length ratio
    β3: shoulder-to-hip width ratio
    β4: total arm length
    β5: head proportion
    β6: forearm-to-upper-arm ratio
    β7: shin-to-thigh ratio
    β8: foot length / depth
    β9: neck length
    """
    dirs: List[List[Vec3]] = [[(0.0, 0.0, 0.0)] * NUM_JOINTS for _ in range(NUM_BETAS)]

    # β0: overall isotropic scale (~10% per sigma)
    for i, (x, y, z) in enumerate(J_TEMPLATE):
        dirs[0][i] = (0.10 * x, 0.10 * y, 0.10 * z)

    # β1: torso/hip lateral width
    for i in (1, 4, 7, 10, 13, 16, 18, 20, 22):
        dirs[1][i] = (-0.018, 0.0, 0.0)
    for i in (2, 5, 8, 11, 14, 17, 19, 21, 23):
        dirs[1][i] = (0.018, 0.0, 0.0)

    # β2: leg-to-torso ratio (+β2 = longer legs, slightly shorter torso)
    for i in (4, 5):
        dirs[2][i] = (0.0, -0.025, 0.0)
    for i in (7, 8, 10, 11):
        dirs[2][i] = (0.0, -0.050, 0.0)
    for i in (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23):
        dirs[2][i] = (0.0, -0.015, 0.0)

    # β3: shoulder-to-hip ratio (+β3 = broader shoulders)
    for i in (13, 16, 18, 20, 22):
        dirs[3][i] = (-0.024, 0.0, 0.0)
    for i in (14, 17, 19, 21, 23):
        dirs[3][i] = (0.024, 0.0, 0.0)
    dirs[3][1] = (0.008, 0.0, 0.0)
    dirs[3][2] = (-0.008, 0.0, 0.0)

    # β4: arm length
    dirs[4][18] = (-0.025, 0.0, 0.0)
    dirs[4][19] = (0.025, 0.0, 0.0)
    for i in (20, 22):
        dirs[4][i] = (-0.050, 0.0, 0.0)
    for i in (21, 23):
        dirs[4][i] = (0.050, 0.0, 0.0)

    # β5: head proportion (+β5 = larger head offset)
    dirs[5][15] = (0.0, 0.022, 0.0)

    # β6: forearm-to-upper-arm ratio
    dirs[6][18] = (0.012, 0.0, 0.0)
    dirs[6][19] = (-0.012, 0.0, 0.0)
    for i in (20, 22):
        dirs[6][i] = (-0.018, 0.0, 0.0)
    for i in (21, 23):
        dirs[6][i] = (0.018, 0.0, 0.0)

    # β7: shin-to-thigh ratio
    for i in (4, 5):
        dirs[7][i] = (0.0, 0.015, 0.0)
    for i in (7, 8, 10, 11):
        dirs[7][i] = (0.0, -0.018, 0.0)

    # β8: foot length / sagittal depth
    dirs[8][10] = (0.0, 0.0, 0.020)
    dirs[8][11] = (0.0, 0.0, 0.020)

    # β9: neck length
    dirs[9][12] = (0.0, 0.015, 0.0)
    dirs[9][15] = (0.0, 0.015, 0.0)

    return tuple(tuple(row) for row in dirs)


J_SHAPEDIRS: Tuple[Tuple[Vec3, ...], ...] = _build_default_shapedirs()


# ---------------------------------------------------------------------------
# Pure-stdlib 3D linear algebra & SO(3) helpers
# ---------------------------------------------------------------------------

def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vscale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vnorm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vunit(a: Vec3) -> Optional[Vec3]:
    n = _vnorm(a)
    if n < 1e-10:
        return None
    return (a[0] / n, a[1] / n, a[2] / n)


def _mat3_eye() -> Mat3:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _mat3_mul(A: Mat3, B: Mat3) -> Mat3:
    return tuple(
        tuple(
            A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c]
            for c in range(3)
        )
        for r in range(3)
    )  # type: ignore[return-value]


def _mat3_vec(A: Mat3, v: Vec3) -> Vec3:
    return (
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    )


def _mat3_T(A: Mat3) -> Mat3:
    return (
        (A[0][0], A[1][0], A[2][0]),
        (A[0][1], A[1][1], A[2][1]),
        (A[0][2], A[1][2], A[2][2]),
    )


def _mat4_from_rt(R: Mat3, t: Vec3) -> Mat4:
    return (
        (R[0][0], R[0][1], R[0][2], t[0]),
        (R[1][0], R[1][1], R[1][2], t[1]),
        (R[2][0], R[2][1], R[2][2], t[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


def rodrigues(axis_angle: Sequence[float]) -> Mat3:
    """Convert a 3D axis-angle vector (radians) to a 3x3 rotation matrix."""
    rx, ry, rz = float(axis_angle[0]), float(axis_angle[1]), float(axis_angle[2])
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-8:
        return (
            (1.0, -rz, ry),
            (rz, 1.0, -rx),
            (-ry, rx, 1.0),
        )
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    c = math.cos(theta)
    s = math.sin(theta)
    v = 1.0 - c
    return (
        (c + kx * kx * v,      kx * ky * v - kz * s, kx * kz * v + ky * s),
        (ky * kx * v + kz * s, c + ky * ky * v,      ky * kz * v - kx * s),
        (kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v),
    )


def rotmat_to_axis_angle(R: Mat3) -> Vec3:
    """Convert a 3x3 rotation matrix to a 3D axis-angle vector (radians)."""
    trace = R[0][0] + R[1][1] + R[2][2]
    cos_t = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-7:
        return (0.0, 0.0, 0.0)
    if abs(math.pi - theta) < 1e-4:
        # Near 180 deg: extract unit axis from diagonal of (R + I) / 2
        ax = math.sqrt(max(0.0, 0.5 * (R[0][0] + 1.0)))
        ay = math.sqrt(max(0.0, 0.5 * (R[1][1] + 1.0)))
        az = math.sqrt(max(0.0, 0.5 * (R[2][2] + 1.0)))
        if ax >= ay and ax >= az:
            if R[0][1] + R[1][0] < 0:
                ay = -ay
            if R[0][2] + R[2][0] < 0:
                az = -az
        elif ay >= ax and ay >= az:
            if R[0][1] + R[1][0] < 0:
                ax = -ax
            if R[1][2] + R[2][1] < 0:
                az = -az
        else:
            if R[0][2] + R[2][0] < 0:
                ax = -ax
            if R[1][2] + R[2][1] < 0:
                ay = -ay
        u = _vunit((ax, ay, az)) or (1.0, 0.0, 0.0)
        return _vscale(u, theta)
    denom = 2.0 * math.sin(theta)
    return (
        theta * (R[2][1] - R[1][2]) / denom,
        theta * (R[0][2] - R[2][0]) / denom,
        theta * (R[1][0] - R[0][1]) / denom,
    )


def rotmat_to_quat(R: Mat3) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a unit quaternion [x, y, z, w] (glTF)."""
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def align_vectors(v_from: Vec3, v_to: Vec3) -> Mat3:
    """Minimal-arc 3x3 rotation matrix mapping v_from onto v_to."""
    u = _vunit(v_from)
    v = _vunit(v_to)
    if u is None or v is None:
        return _mat3_eye()
    dot = max(-1.0, min(1.0, _vdot(u, v)))
    if dot > 1.0 - 1e-8:
        return _mat3_eye()
    if dot < -1.0 + 1e-8:
        # 180-degree rotation around any axis orthogonal to u
        ref = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = _vunit(_vcross(u, ref)) or (0.0, 0.0, 1.0)
        return rodrigues(_vscale(axis, math.pi))
    axis = _vunit(_vcross(u, v))
    if axis is None:
        return _mat3_eye()
    angle = math.acos(dot)
    return rodrigues(_vscale(axis, angle))


# ---------------------------------------------------------------------------
# Template & Forward Kinematics
# ---------------------------------------------------------------------------

def _is_finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Largest finite float32 value. Template joint positions and shape
# directions feed forward kinematics and mesh building, whose outputs
# are stored as float32 (glTF FLOAT accessors packed with
# struct.pack("<f") in mesh.py), so a finite double outside this range
# loads fine but can never be written back out -- packing raises
# OverflowError at export time, and shapedirs can overflow to inf in
# J(beta) and leak Infinity tokens into the glTF JSON. Rejecting it at
# load keeps the invariant "whatever loads, exports" and matches
# struct.pack, which accepts |x| <= _FLOAT32_MAX exactly. Mirrors the
# same guard in mesh.load_mesh_template (mesh imports smpl, so the
# helper cannot be shared from there).
_FLOAT32_MAX = 3.4028234663852886e38  # (2 - 2**-23) * 2**127


def _is_float32_number(value: object) -> bool:
    return _is_finite_number(value) and abs(value) <= _FLOAT32_MAX


def _json_vec3(value: object, label: str) -> Vec3:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element list of finite numbers")
    if any(not _is_finite_number(c) for c in value):
        raise ValueError(f"{label} must contain only finite numbers")
    if any(not _is_float32_number(c) for c in value):
        raise ValueError(f"{label} must contain only numbers within the float32 range")
    return (float(value[0]), float(value[1]), float(value[2]))


def load_template(path: str) -> dict:
    """Load an external SMPL joint template JSON (`j_template` 24x3,
    optional `j_shapedirs` Kx24x3) to substitute for the neutral default."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("template root must be a JSON object")
    jt = raw.get("j_template")
    if not isinstance(jt, list) or len(jt) != NUM_JOINTS:
        raise ValueError(f"j_template must have {NUM_JOINTS} 3D points")
    j_template = tuple(_json_vec3(p, f"j_template[{i}]") for i, p in enumerate(jt))
    sd = raw.get("j_shapedirs")
    if sd is not None:
        if not isinstance(sd, list) or not sd:
            raise ValueError("j_shapedirs must be a non-empty list")
        bases = []
        for k, basis in enumerate(sd):
            if not isinstance(basis, list) or len(basis) != NUM_JOINTS:
                raise ValueError(f"j_shapedirs[{k}] must have {NUM_JOINTS} 3D points")
            bases.append(tuple(
                _json_vec3(p, f"j_shapedirs[{k}][{i}]")
                for i, p in enumerate(basis)
            ))
        j_shapedirs = tuple(bases)
    else:
        j_shapedirs = J_SHAPEDIRS
    return {
        "name": str(raw.get("name", "external_smpl_template")),
        "j_template": j_template,
        "j_shapedirs": j_shapedirs,
    }


def _validate_template_points(points: object, label: str) -> None:
    if not isinstance(points, (list, tuple)) or len(points) != NUM_JOINTS:
        raise ValueError(f"'{label}' must have {NUM_JOINTS} 3D points")
    for i, p in enumerate(points):
        if not isinstance(p, (list, tuple)) or len(p) != 3:
            raise ValueError(
                f"'{label}[{i}]' must be a 3-element list of finite numbers"
            )
        if any(not _is_float32_number(c) for c in p):
            raise ValueError(
                f"'{label}[{i}]' must contain only finite numbers "
                "within the float32 range"
            )


def validate_template_dict(template: dict) -> None:
    """Check a caller-supplied template dict against the invariants
    `load_template` guarantees, raising ValueError on any violation.

    A template dict handed straight to `fit`, `build_mesh`, the
    exporters, or the soft-body simulators bypasses `load_template`,
    the one boundary that rejects malformed templates, and the
    consumers themselves do not defend against a malformed dict —
    mostly they fail *silently* on one: a NaN or infinite joint
    position propagates through forward kinematics into mesh vertices
    and lands in the glTF JSON as a bare `NaN`/`Infinity` token (and
    in OBJ text as `nan`), a value beyond the float32 range survives
    mesh building and only explodes as an OverflowError when the
    exporter packs it, a 25th joint point or a 4-component point is
    silently dropped, an empty `j_shapedirs` silently disables shape
    variation, and a bool is silently read as 0/1. Each check below
    mirrors a rejection `load_template` already makes for the same
    class, so the pass-through boundary rejects what the load boundary
    rejects; nothing is repaired and the dict is not mutated. The
    `name` key is deliberately not checked: `load_template` defaults
    it rather than rejecting, and `fit` — its only reader — applies
    the same default.
    """
    if not isinstance(template, dict):
        raise ValueError("template must be a dict as produced by load_template")
    if "j_template" not in template:
        raise ValueError("template is missing required key 'j_template'")
    _validate_template_points(template["j_template"], "j_template")
    if "j_shapedirs" not in template:
        raise ValueError("template is missing required key 'j_shapedirs'")
    j_shapedirs = template["j_shapedirs"]
    if not isinstance(j_shapedirs, (list, tuple)) or not j_shapedirs:
        raise ValueError("'j_shapedirs' must be a non-empty list")
    for k, basis in enumerate(j_shapedirs):
        _validate_template_points(basis, f"j_shapedirs[{k}]")


def _validate_betas(values: object, label: str) -> None:
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= NUM_BETAS:
        raise ValueError(
            f"{label} must have between 1 and {NUM_BETAS} shape coefficients"
        )
    if any(not _is_float32_number(b) for b in values):
        raise ValueError(
            f"{label} must contain only finite numbers "
            "within the float32 range"
        )


def _validate_thetas(values: object, label: str) -> None:
    if not isinstance(values, (list, tuple)) or len(values) != 3 * NUM_JOINTS:
        raise ValueError(f"{label} must have {3 * NUM_JOINTS} floats")
    if any(not _is_float32_number(t) for t in values):
        raise ValueError(
            f"{label} must contain only finite numbers "
            "within the float32 range"
        )


def _validate_transl(values: object, label: str) -> None:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{label} must be a 3-element list of finite numbers")
    if any(not _is_float32_number(c) for c in values):
        raise ValueError(
            f"{label} must contain only finite numbers "
            "within the float32 range"
        )


def validate_fit_dict(fit: dict, label: str = "fit") -> None:
    """Check a caller-supplied SMPL fit dict against the invariants
    `fit` guarantees, raising ValueError on any violation.

    A fit dict handed straight to the scene/clip exporters bypasses
    `fit`, and the consumers themselves do not defend against a
    malformed dict — mostly they fail *silently* on one: a NaN shape
    coefficient or joint angle propagates through forward kinematics
    into mesh vertices and lands in the glTF binary as a packed NaN
    (and in OBJ/BVH text as `nan`), while a missing key escapes as a
    bare KeyError and a short `transl` as a bare IndexError. Each check
    below mirrors what `fit` emits: `betas` carries between 1 and
    NUM_BETAS coefficients (the range `rest_joints` consumes — extra
    coefficients would be silently dropped), `thetas` is the full
    3 * NUM_JOINTS axis-angle vector `forward_kinematics` requires,
    and `transl` is one 3D point. Nothing is repaired and the dict is
    not mutated.
    """
    if not isinstance(fit, dict):
        raise ValueError(f"{label} must be a dict as produced by smpl.fit")
    if "betas" not in fit:
        raise ValueError(f"{label} is missing required key 'betas'")
    _validate_betas(fit["betas"], f"{label}['betas']")
    if "thetas" not in fit:
        raise ValueError(f"{label} is missing required key 'thetas'")
    _validate_thetas(fit["thetas"], f"{label}['thetas']")
    if "transl" not in fit:
        raise ValueError(f"{label} is missing required key 'transl'")
    _validate_transl(fit["transl"], f"{label}['transl']")


def rest_joints(
    betas: Sequence[float],
    *,
    j_template: Sequence[Vec3] = J_TEMPLATE,
    j_shapedirs: Sequence[Sequence[Vec3]] = J_SHAPEDIRS,
) -> List[Vec3]:
    """Compute shaped T-pose joint locations J(β) = J_template + Σ β_k * D_k."""
    out = [list(p) for p in j_template]
    k_max = min(len(betas), len(j_shapedirs))
    for k in range(k_max):
        bk = float(betas[k])
        if abs(bk) < 1e-12:
            continue
        dk = j_shapedirs[k]
        for i in range(NUM_JOINTS):
            out[i][0] += bk * dk[i][0]
            out[i][1] += bk * dk[i][1]
            out[i][2] += bk * dk[i][2]
    return [(p[0], p[1], p[2]) for p in out]


def forward_kinematics(
    betas: Sequence[float],
    thetas: Sequence[float],
    transl: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    j_template: Sequence[Vec3] = J_TEMPLATE,
    j_shapedirs: Sequence[Sequence[Vec3]] = J_SHAPEDIRS,
) -> dict:
    """SMPL-24 forward kinematics.

    Args:
        betas: shape vector (up to 10 floats).
        thetas: 72-float axis-angle pose vector (24 joints x 3 radians).
        transl: 3-float root translation in metres.

    Returns dict with:
        rest_joints: 24 Vec3 rest positions J(β)
        joints: 24 Vec3 posed world positions
        local_rotations: 24 Mat3 local rotations
        world_rotations: 24 Mat3 world rotations
        world_transforms: 24 Mat4 world transforms
        inv_bind_matrices: 24 Mat4 inverse bind matrices (translation -J_rest)
    """
    if len(thetas) != NUM_JOINTS * 3:
        raise ValueError(f"thetas must have {NUM_JOINTS * 3} floats")
    rest = rest_joints(betas, j_template=j_template, j_shapedirs=j_shapedirs)
    t0 = (float(transl[0]), float(transl[1]), float(transl[2]))

    local_rots: List[Mat3] = []
    world_rots: List[Mat3] = []
    world_pos: List[Vec3] = []
    world_mats: List[Mat4] = []
    ibms: List[Mat4] = []

    for i in range(NUM_JOINTS):
        aa = (thetas[3 * i], thetas[3 * i + 1], thetas[3 * i + 2])
        rl = rodrigues(aa)
        local_rots.append(rl)
        p = SMPL_PARENTS[i]
        if p < 0:
            rw = rl
            pw = _vadd(rest[i], t0)
        else:
            rw = _mat3_mul(world_rots[p], rl)
            offset = _vsub(rest[i], rest[p])
            pw = _vadd(world_pos[p], _mat3_vec(world_rots[p], offset))
        world_rots.append(rw)
        world_pos.append(pw)
        world_mats.append(_mat4_from_rt(rw, pw))
        ibms.append(_mat4_from_rt(_mat3_eye(), (-rest[i][0], -rest[i][1], -rest[i][2])))

    return {
        "rest_joints": rest,
        "joints": world_pos,
        "local_rotations": local_rots,
        "world_rotations": world_rots,
        "world_transforms": world_mats,
        "inv_bind_matrices": ibms,
    }


# ---------------------------------------------------------------------------
# Fitting: 3D joints -> (betas, thetas, transl)
# ---------------------------------------------------------------------------

# Bone pairs used to fit 10D shape parameters β against observed 3D lengths.
_SHAPE_BONES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2),       # pelvis -> hips
    (0, 9),               # pelvis -> chest (spine3)
    (9, 12),              # chest -> neck
    (12, 15),             # neck -> head
    (16, 17),             # shoulder span
    (1, 2),               # hip span
    (16, 18), (17, 19),   # upper arms
    (18, 20), (19, 21),   # forearms
    (1, 4), (2, 5),       # thighs
    (4, 7), (5, 8),       # shins
    (7, 10), (8, 11),     # feet
)

# Primary kinematic child used to analytically initialize each SMPL joint's rotation.
_PRIMARY_CHILD: Dict[int, int] = {
    3: 6,    # spine1 -> spine2
    6: 9,    # spine2 -> spine3
    9: 12,   # spine3 -> neck
    12: 15,  # neck -> head
    13: 16,  # left_collar -> left_shoulder
    14: 17,  # right_collar -> right_shoulder
    16: 18,  # left_shoulder -> left_elbow
    17: 19,  # right_shoulder -> right_elbow
    18: 20,  # left_elbow -> left_wrist
    19: 21,  # right_elbow -> right_wrist
    1: 4,    # left_hip -> left_knee
    2: 5,    # right_hip -> right_knee
    4: 7,    # left_knee -> left_ankle
    5: 8,    # right_knee -> right_ankle
    7: 10,   # left_ankle -> left_foot
    8: 11,   # right_ankle -> right_foot
}

# Joints refined during iterative pose optimization (excludes leaf tips).
_ACTIVE_POSE_JOINTS: Tuple[int, ...] = (
    0, 3, 6, 9, 12, 13, 14, 16, 17, 18, 19, 1, 2, 4, 5, 7, 8
)


def _extract_target_3d(
    depth_res: dict,
) -> Tuple[Dict[int, Vec3], Dict[int, float], Dict[int, str]]:
    """Map Slice 3D metric joints into SMPL-24 target dictionary."""
    jm = depth_res.get("joints_m") or {}
    targets: Dict[int, Vec3] = {}
    weights: Dict[int, float] = {}
    source_states: Dict[int, str] = {}

    for s_name, smpl_idx in SLICE_TO_SMPL.items():
        entry = jm.get(s_name)
        if entry is None:
            continue
        targets[smpl_idx] = (float(entry["x"]), float(entry["y"]), float(entry["z"]))
        xy_state = entry.get("xy_state", PREDICTED)
        conf = float(entry.get("confidence", 0.5))
        # Observed 2D joints carry higher fitting weight than prior-filled ones
        weights[smpl_idx] = max(0.15, conf * (1.0 if xy_state == OBSERVED else 0.45))
        source_states[smpl_idx] = xy_state

    # Interpolate SMPL joints absent from Slice's 19-joint vocabulary (docs/SMPL.md)
    if 0 in targets and 9 in targets:
        if 3 not in targets:
            targets[3] = _vadd(_vscale(targets[0], 0.67), _vscale(targets[9], 0.33))
            weights[3] = 0.25
            source_states[3] = "interpolated"
        targets[6] = _vadd(_vscale(targets[0], 0.33), _vscale(targets[9], 0.67))
        weights[6] = 0.25
        source_states[6] = "interpolated"

    if 9 in targets and 16 in targets:
        targets[13] = _vadd(_vscale(targets[9], 0.55), _vscale(targets[16], 0.45))
        weights[13] = 0.25
        source_states[13] = "interpolated"
    if 9 in targets and 17 in targets:
        targets[14] = _vadd(_vscale(targets[9], 0.55), _vscale(targets[17], 0.45))
        weights[14] = 0.25
        source_states[14] = "interpolated"

    for i in range(NUM_JOINTS):
        if i not in source_states:
            source_states[i] = "prior"

    return targets, weights, source_states


def _fit_betas(
    targets: Dict[int, Vec3],
    weights: Dict[int, float],
    *,
    j_template: Sequence[Vec3] = J_TEMPLATE,
    j_shapedirs: Sequence[Sequence[Vec3]] = J_SHAPEDIRS,
    reg: float = 0.004,
    iters: int = 20,
) -> List[float]:
    """Fit 10D betas to target 3D bone lengths via regularized coordinate descent."""
    n_b = len(j_shapedirs)
    betas = [0.0] * n_b

    obs_bones: List[Tuple[int, int, float, float]] = []
    for a, b in _SHAPE_BONES:
        if a in targets and b in targets:
            length = _vnorm(_vsub(targets[b], targets[a]))
            if length > 1e-4:
                w = min(weights.get(a, 0.5), weights.get(b, 0.5))
                obs_bones.append((a, b, length, w))
    if not obs_bones:
        return betas

    def loss(bvec: Sequence[float]) -> float:
        j = rest_joints(bvec, j_template=j_template, j_shapedirs=j_shapedirs)
        err = 0.0
        for a, b, target_l, w in obs_bones:
            cur_l = _vnorm(_vsub(j[b], j[a]))
            diff = cur_l - target_l
            err += w * diff * diff
        err += reg * sum(x * x for x in bvec)
        return err

    step = 0.4
    cur_loss = loss(betas)
    for _ in range(iters):
        improved = False
        for k in range(n_b):
            orig = betas[k]
            best_val = orig
            best_l = cur_loss
            for delta in (-step, step):
                cand = max(-4.0, min(4.0, orig + delta))
                if cand == orig:
                    continue
                betas[k] = cand
                l_val = loss(betas)
                if l_val + 1e-10 < best_l:
                    best_l = l_val
                    best_val = cand
                    improved = True
            betas[k] = best_val
            cur_loss = best_l
        if not improved:
            step *= 0.5
            if step < 1e-3:
                break
    return [round(b, 5) for b in betas]


def _estimate_global_orient(targets: Dict[int, Vec3]) -> Mat3:
    """Estimate root rotation R_0 from torso up-axis and lateral hip/shoulder axis."""
    # Up axis: pelvis -> chest/neck
    up_raw: Optional[Vec3] = None
    if 0 in targets and 9 in targets:
        up_raw = _vsub(targets[9], targets[0])
    elif 0 in targets and 12 in targets:
        up_raw = _vsub(targets[12], targets[0])
    up = _vunit(up_raw) if up_raw else (0.0, 1.0, 0.0)
    if up is None:
        up = (0.0, 1.0, 0.0)

    # Right axis: left -> right (+X in template)
    right_raw: Optional[Vec3] = None
    if 16 in targets and 17 in targets:
        right_raw = _vsub(targets[17], targets[16])
    elif 1 in targets and 2 in targets:
        right_raw = _vsub(targets[2], targets[1])
    if right_raw is None:
        return align_vectors((0.0, 1.0, 0.0), up)

    # Gram-Schmidt orthonormal basis [right, up, forward]
    proj = _vdot(right_raw, up)
    right_ortho = _vsub(right_raw, _vscale(up, proj))
    right = _vunit(right_ortho)
    if right is None:
        return align_vectors((0.0, 1.0, 0.0), up)
    fwd = _vunit(_vcross(right, up))
    if fwd is None:
        return align_vectors((0.0, 1.0, 0.0), up)
    # Columns of R_0 are the world directions of template +X, +Y, +Z
    return (
        (right[0], up[0], fwd[0]),
        (right[1], up[1], fwd[1]),
        (right[2], up[2], fwd[2]),
    )


def _init_thetas(
    rest: Sequence[Vec3],
    targets: Dict[int, Vec3],
    transl: Vec3,
) -> List[float]:
    """Analytical bone-alignment initialization of SMPL-24 axis-angle pose."""
    thetas = [0.0] * (NUM_JOINTS * 3)
    r0 = _estimate_global_orient(targets)
    aa0 = rotmat_to_axis_angle(r0)
    thetas[0], thetas[1], thetas[2] = aa0

    world_rots: List[Mat3] = [_mat3_eye()] * NUM_JOINTS
    world_pos: List[Vec3] = [(0.0, 0.0, 0.0)] * NUM_JOINTS
    world_rots[0] = r0
    world_pos[0] = _vadd(rest[0], transl)

    for i in range(1, NUM_JOINTS):
        p = SMPL_PARENTS[i]
        offset = _vsub(rest[i], rest[p])
        world_pos[i] = _vadd(world_pos[p], _mat3_vec(world_rots[p], offset))

        child = _PRIMARY_CHILD.get(i)
        if child is not None and child in targets:
            b_rest = _vsub(rest[child], rest[i])
            b_world = _vsub(targets[child], world_pos[i])
            b_local = _mat3_vec(_mat3_T(world_rots[p]), b_world)
            r_local = align_vectors(b_rest, b_local)
            aa = rotmat_to_axis_angle(r_local)
            # Clamp extreme twist/angle to physiological range (<= 165 deg)
            ang = _vnorm(aa)
            max_ang = math.radians(165.0)
            if ang > max_ang:
                aa = _vscale(aa, max_ang / ang)
                r_local = rodrigues(aa)
            thetas[3 * i : 3 * i + 3] = list(aa)
            world_rots[i] = _mat3_mul(world_rots[p], r_local)
        else:
            world_rots[i] = world_rots[p]

    return thetas


def _refine_thetas(
    betas: Sequence[float],
    thetas: List[float],
    transl: Vec3,
    targets: Dict[int, Vec3],
    weights: Dict[int, float],
    *,
    j_template: Sequence[Vec3] = J_TEMPLATE,
    j_shapedirs: Sequence[Sequence[Vec3]] = J_SHAPEDIRS,
    pose_reg: float = 0.0005,
    iters: int = 12,
) -> List[float]:
    """Damped coordinate-descent refinement of SMPL pose parameters."""
    if not targets:
        return thetas

    def objective(th: Sequence[float]) -> float:
        fk = forward_kinematics(
            betas, th, transl, j_template=j_template, j_shapedirs=j_shapedirs
        )
        jpos = fk["joints"]
        err = 0.0
        for idx, tpos in targets.items():
            d = _vsub(jpos[idx], tpos)
            err += weights.get(idx, 0.5) * _vdot(d, d)
        # Regularize body pose (exclude global_orient indices 0..2)
        err += pose_reg * sum(x * x for x in th[3:])
        return err

    cur = list(thetas)
    cur_loss = objective(cur)
    step = 0.12  # radians
    for _ in range(iters):
        improved = False
        for j_idx in _ACTIVE_POSE_JOINTS:
            for axis in range(3):
                k = 3 * j_idx + axis
                orig = cur[k]
                best_v = orig
                best_l = cur_loss
                for delta in (-step, step):
                    cur[k] = orig + delta
                    l_val = objective(cur)
                    if l_val + 1e-10 < best_l:
                        best_l = l_val
                        best_v = cur[k]
                        improved = True
                cur[k] = best_v
                cur_loss = best_l
        if not improved:
            step *= 0.5
            if step < 0.005:
                break
    return cur


def fit(
    skel: Skeleton,
    *,
    depth_result: Optional[dict] = None,
    template: Optional[dict] = None,
    model: Optional[str] = None,
    iterations: int = 12,
) -> dict:
    """Fit SMPL-24 (β, θ, transl) parameters to a Slice Skeleton.

    Runs `slice.depth.estimate` automatically if `depth_result` is not
    supplied. Every output field carries the Slice honesty contract:
    SMPL parameters are always `state = "predicted"`.

    `depth_result` is an optional depth result dict as produced by
    `slice.depth.estimate` (or `multiview3d.triangulate_skeletons`);
    a caller-supplied one is checked with
    `depth.validate_depth_result` and rejected with ValueError when
    it violates the invariants the producers guarantee.

    `template` is an optional SMPL joint template dict as produced by
    `load_template`; a caller-supplied one is checked with
    `validate_template_dict` and rejected with ValueError when it
    violates the invariants `load_template` guarantees.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) \
            or iterations < 0:
        # a NaN or negative count silently behaved as 0 (the `> 0`
        # gate below just skipped refinement) and returned an
        # unrefined fit indistinguishable from a refined one
        raise ValueError("iterations must be a non-negative integer")
    if depth_result is not None:
        # a caller-supplied result bypasses depth.estimate, the one
        # boundary that guarantees the joints_m shape; an unchecked
        # dict let NaN coordinates propagate into a NaN fit presented
        # as normal, and a falsy non-dict was silently replaced by a
        # fresh estimate via the old `or` fallback
        depth_mod.validate_depth_result(depth_result)
        d_res = depth_result
    else:
        d_res = depth_mod.estimate(skel, model=model)
    if template:
        validate_template_dict(template)
    j_tpl = template["j_template"] if template else J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else J_SHAPEDIRS
    # `name` is the one template field load_template defaults instead
    # of requiring; apply the same default here rather than KeyError.
    tpl_name = (
        str(template.get("name", "external_smpl_template"))
        if template else "slice_neutral_smpl24"
    )

    targets, weights, source_states = _extract_target_3d(d_res)

    if not targets:
        zero_betas = [0.0] * len(j_sd)
        zero_thetas = [0.0] * (NUM_JOINTS * 3)
        fk = forward_kinematics(
            zero_betas, zero_thetas, (0.0, 0.0, 0.0),
            j_template=j_tpl, j_shapedirs=j_sd,
        )
        return {
            "model_source": tpl_name,
            "state": PREDICTED,
            "basis": "no mapped joints available; returned neutral T-pose",
            "betas": zero_betas,
            "global_orient": [0.0, 0.0, 0.0],
            "body_pose": [0.0] * ((NUM_JOINTS - 1) * 3),
            "thetas": zero_thetas,
            "transl": [0.0, 0.0, 0.0],
            "fit_error_m": None,
            "reprojection_error_px": None,
            "joints_3d": {
                SMPL_JOINTS[i]: {
                    "index": i,
                    "x": round(fk["joints"][i][0], 5),
                    "y": round(fk["joints"][i][1], 5),
                    "z": round(fk["joints"][i][2], 5),
                    "state": PREDICTED,
                    "source_state": "prior",
                    "confidence": 0.0,
                }
                for i in range(NUM_JOINTS)
            },
        }

    # Stage 1: fit 10D shape betas to observed 3D bone lengths
    betas = _fit_betas(targets, weights, j_template=j_tpl, j_shapedirs=j_sd)
    rest = rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)
    transl = targets.get(0, (0.0, 0.0, 0.0))

    # Stage 2: analytical bone alignment + damped coordinate-descent refinement
    thetas = _init_thetas(rest, targets, transl)
    if iterations > 0:
        thetas = _refine_thetas(
            betas, thetas, transl, targets, weights,
            j_template=j_tpl, j_shapedirs=j_sd, iters=iterations,
        )

    fk = forward_kinematics(
        betas, thetas, transl, j_template=j_tpl, j_shapedirs=j_sd
    )

    # Evaluate RMS 3D error on directly mapped Slice joints
    mapped_sq_errs: List[float] = []
    reproj_errs: List[float] = []
    px_per_m = d_res.get("px_per_m") or 0.0
    for s_name, smpl_idx in SLICE_TO_SMPL.items():
        if smpl_idx not in targets:
            continue
        p_fit = fk["joints"][smpl_idx]
        p_tgt = targets[smpl_idx]
        d3 = _vsub(p_fit, p_tgt)
        mapped_sq_errs.append(_vdot(d3, d3))
        if px_per_m > 0:
            reproj_errs.append(math.hypot(d3[0], d3[1]) * px_per_m)

    rms_m = (
        math.sqrt(sum(mapped_sq_errs) / len(mapped_sq_errs))
        if mapped_sq_errs
        else None
    )
    mean_reproj_px = (
        sum(reproj_errs) / len(reproj_errs) if reproj_errs else None
    )

    joints_out: Dict[str, dict] = {}
    for i, name in enumerate(SMPL_JOINTS):
        p = fk["joints"][i]
        s_state = source_states[i]
        s_name = SMPL_TO_SLICE.get(i)
        conf = (
            float(skel.joints[s_name].confidence)
            if s_name and s_name in skel.joints
            else 0.35 if s_state == "interpolated" else 0.15
        )
        joints_out[name] = {
            "index": i,
            "x": round(p[0], 5),
            "y": round(p[1], 5),
            "z": round(p[2], 5),
            "state": PREDICTED,
            "source_state": s_state,
            "confidence": round(conf, 3),
        }

    thetas_rounded = [round(t, 5) for t in thetas]
    return {
        "model_source": tpl_name,
        "state": PREDICTED,
        "basis": (
            f"SMPL-24 θ/β fit ({tpl_name}) over {d_res.get('estimator', 'depth')}; "
            "all 3D parameters are inferred, not directly measured"
        ),
        "betas": betas,
        "global_orient": thetas_rounded[:3],
        "body_pose": thetas_rounded[3:],
        "thetas": thetas_rounded,
        "transl": [round(transl[0], 5), round(transl[1], 5), round(transl[2], 5)],
        "fit_error_m": round(rms_m, 5) if rms_m is not None else None,
        "reprojection_error_px": (
            round(mean_reproj_px, 3) if mean_reproj_px is not None else None
        ),
        "joints_3d": joints_out,
    }
