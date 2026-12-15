"""Multi-view 3D camera calibration, DLT + Levenberg-Marquardt triangulation, and SMPL-24 fitting.

Resolves monocular depth ambiguity when 2 or more calibrated camera views observe
the same subject simultaneously. Pure Python standard library implementation
(Jacobi 4x4 symmetric eigensolver for homogeneous DLT + 3x3 Levenberg-Marquardt
reprojection refinement + leave-one-out outlier rejection).

Honesty contract
----------------
- Joints triangulated from >= 2 views with positive cheirality and >= 5 deg
  stereo parallax angle are marked `state = "observed"` (triangulated metric 3D)
  with explicit `reproj_error_px` and `triangulation_angle_deg`.
- Joints seen in fewer than 2 views fall back to monocular depth aligned to the
  triangulated root/scale and remain marked `state = "predicted"`.
- Fitted SMPL-24 parameters (`betas`, `thetas`, surface mesh) remain marked
  `state = "predicted"` since the parametric body surface is inferred from
  sparse 3D joint positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import depth, smpl
from .skeleton import OBSERVED, PREDICTED, Skeleton

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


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


def _is_finite_number(value: object) -> bool:
    # mirrors the same helper in smpl/depth (duplicated rather than
    # imported private, as elsewhere in this codebase)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _vunit(a: Vec3) -> Vec3:
    n = _vnorm(a)
    if n < 1e-12:
        return (0.0, 0.0, 1.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _mat3_vec(R: Mat3, v: Vec3) -> Vec3:
    return (
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    )


def _mat3_t_vec(R: Mat3, v: Vec3) -> Vec3:
    return (
        R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
        R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
        R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
    )


@dataclass(frozen=True)
class Camera3D:
    """Calibrated pinhole camera in right-handed Y-up world coordinates.

    Camera coordinates use OpenCV / computer-vision image convention:
    `+X` right, `+Y` down (pixel `v` increases downward), `+Z` forward.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    R: Mat3
    t: Vec3
    name: str = "cam"

    @classmethod
    def look_at(
        cls,
        position: Sequence[float],
        target: Sequence[float] = (0.0, 0.9, 0.0),
        up: Sequence[float] = (0.0, 1.0, 0.0),
        *,
        fov_deg: float = 50.0,
        width: int = 640,
        height: int = 480,
        name: str = "cam",
    ) -> "Camera3D":
        """Construct a pinhole camera at `position` looking toward `target`."""
        if not math.isfinite(fov_deg) or not 0.0 < fov_deg < 180.0:
            # fov=0 divided by tan(0) below; a NaN fov produced a
            # camera whose focal lengths were NaN, labelled calibrated
            raise ValueError("fov_deg must be in (0, 180)")
        for label, dim in (("width", width), ("height", height)):
            if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"{label} must be a positive integer")
        for label, vec in (("position", position), ("target", target),
                           ("up", up)):
            if not isinstance(vec, (list, tuple)) or len(vec) != 3 \
                    or any(not _is_finite_number(c) for c in vec):
                # unchecked indexing below turned a NaN component into
                # an all-NaN "calibrated" camera, a huge int into a
                # bare OverflowError, and a short sequence into a bare
                # IndexError; from_dict rejects the same shapes
                raise ValueError(f"'{label}' must have 3 finite numbers")
        pos = (float(position[0]), float(position[1]), float(position[2]))
        tgt = (float(target[0]), float(target[1]), float(target[2]))
        up_v = (float(up[0]), float(up[1]), float(up[2]))

        z_axis = _vunit(_vsub(tgt, pos))          # forward (+Z_cam)
        x_axis = _vunit(_vcross(z_axis, up_v))    # right (+X_cam)
        y_axis = _vunit(_vcross(z_axis, x_axis))  # down (+Y_cam in image space)

        R: Mat3 = (x_axis, y_axis, z_axis)
        t = _vscale(_mat3_vec(R, pos), -1.0)
        f = 0.5 * float(width) / math.tan(math.radians(fov_deg) * 0.5)
        return cls(
            fx=f, fy=f, cx=width * 0.5, cy=height * 0.5,
            width=int(width), height=int(height),
            R=R, t=t, name=name,
        )

    def camera_center(self) -> Vec3:
        """World-space camera optical center C = -R^T t."""
        return _vscale(_mat3_t_vec(self.R, self.t), -1.0)

    def world_to_cam(self, pt: Sequence[float]) -> Vec3:
        if not isinstance(pt, (list, tuple)) or len(pt) != 3 \
                or any(not _is_finite_number(c) for c in pt):
            raise ValueError("'pt' must have 3 finite numbers")
        p = (float(pt[0]), float(pt[1]), float(pt[2]))
        return _vadd(_mat3_vec(self.R, p), self.t)

    def project(self, pt: Sequence[float]) -> Tuple[float, float, float]:
        """Project a world 3D point -> `(u, v, z_cam)` in pixels and meters."""
        xc, yc, zc = self.world_to_cam(pt)
        z_safe = zc if abs(zc) > 1e-9 else (1e-9 if zc >= 0 else -1e-9)
        u = self.fx * (xc / z_safe) + self.cx
        v = self.fy * (yc / z_safe) + self.cy
        return (u, v, zc)

    def projection_matrix(self) -> List[List[float]]:
        """Return 3x4 projection matrix P = K [R | t]."""
        r0, r1, r2 = self.R
        tx, ty, tz = self.t
        p0 = [
            self.fx * r0[0] + self.cx * r2[0],
            self.fx * r0[1] + self.cx * r2[1],
            self.fx * r0[2] + self.cx * r2[2],
            self.fx * tx + self.cx * tz,
        ]
        p1 = [
            self.fy * r1[0] + self.cy * r2[0],
            self.fy * r1[1] + self.cy * r2[1],
            self.fy * r1[2] + self.cy * r2[2],
            self.fy * ty + self.cy * tz,
        ]
        p2 = [r2[0], r2[1], r2[2], tz]
        return [p0, p1, p2]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "fx": round(self.fx, 4),
            "fy": round(self.fy, 4),
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "width": self.width,
            "height": self.height,
            "R": [[round(c, 6) for c in row] for row in self.R],
            "t": [round(c, 6) for c in self.t],
            "center": [round(c, 6) for c in self.camera_center()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera3D":
        """Rebuild a camera from a `to_dict` dict, checking the shape
        `to_dict` guarantees and raising ValueError on any violation.

        The unchecked reads this replaces let a missing key escape as
        a bare KeyError, a NaN focal length through into NaN
        projections presented as calibrated output, a wrong-shaped
        `R`/`t` through into bare unpack/index errors in the
        projection math, a negative width through (where `look_at`,
        the other constructor, rejects it), and a float width through
        as a silently truncated int. Nothing is repaired.
        """
        if not isinstance(d, dict):
            raise ValueError("camera must be a dict as produced by Camera3D.to_dict")
        for key in ("fx", "fy", "cx", "cy", "width", "height", "R", "t"):
            if key not in d:
                raise ValueError(f"camera is missing required key '{key}'")
        for key in ("fx", "fy"):
            if not _is_finite_number(d[key]) or d[key] <= 0:
                raise ValueError(f"'{key}' must be a positive finite number")
        for key in ("cx", "cy"):
            if not _is_finite_number(d[key]):
                raise ValueError(f"'{key}' must be a finite number")
        for key in ("width", "height"):
            if isinstance(d[key], bool) or not isinstance(d[key], int) \
                    or d[key] <= 0:
                raise ValueError(f"'{key}' must be a positive integer")
        raw_R = d["R"]
        if not isinstance(raw_R, (list, tuple)) or len(raw_R) != 3:
            raise ValueError("'R' must have 3 rows of 3 finite numbers")
        rows = []
        for i, row in enumerate(raw_R):
            if not isinstance(row, (list, tuple)) or len(row) != 3 \
                    or any(not _is_finite_number(c) for c in row):
                raise ValueError(f"'R[{i}]' must have 3 finite numbers")
            rows.append(tuple(float(c) for c in row))
        raw_t = d["t"]
        if not isinstance(raw_t, (list, tuple)) or len(raw_t) != 3 \
                or any(not _is_finite_number(c) for c in raw_t):
            raise ValueError("'t' must have 3 finite numbers")
        return cls(
            fx=float(d["fx"]), fy=float(d["fy"]),
            cx=float(d["cx"]), cy=float(d["cy"]),
            width=int(d["width"]), height=int(d["height"]),
            R=tuple(rows), t=tuple(float(c) for c in raw_t),
            name=str(d.get("name", "cam")),
        )


def orbit_rig(
    n_views: int = 2,
    *,
    radius: float = 3.2,
    height: float = 0.9,
    target: Vec3 = (0.0, 0.9, 0.0),
    azimuths_deg: Optional[Sequence[float]] = None,
    fov_deg: float = 50.0,
    width: int = 640,
    height_px: int = 480,
) -> List[Camera3D]:
    """Create a ring of calibrated pinhole cameras orbiting `target`."""
    if isinstance(n_views, bool) or not isinstance(n_views, int) \
            or n_views < 2:
        # the max(2, ...) floor below silently turned a request for
        # 0, 1 or NaN views into a 2-camera rig
        raise ValueError("n_views must be an integer of at least 2")
    if not math.isfinite(radius) or radius <= 0:
        # a NaN radius produced cameras whose rotation matrices were
        # all NaN; a negative one mirrored the ring through the target
        raise ValueError("radius must be positive and finite")
    if not math.isfinite(height):
        raise ValueError("height must be finite")
    if azimuths_deg is not None:
        for az in azimuths_deg:
            if not math.isfinite(float(az)):
                raise ValueError("azimuths_deg must be finite")
    if azimuths_deg is None:
        if n_views == 2:
            azimuths_deg = (0.0, 90.0)
        else:
            azimuths_deg = [i * (360.0 / max(2, n_views)) for i in range(max(2, n_views))]
    cams: List[Camera3D] = []
    for idx, az in enumerate(azimuths_deg):
        rad = math.radians(float(az))
        pos = (
            target[0] + radius * math.sin(rad),
            height,
            target[2] + radius * math.cos(rad),
        )
        cams.append(Camera3D.look_at(
            pos, target=target, fov_deg=fov_deg,
            width=width, height=height_px, name=f"cam_{idx}",
        ))
    return cams


def _jacobi_smallest_eigenvector_4x4(M: List[List[float]], max_sweeps: int = 40) -> List[float]:
    """Compute the unit eigenvector of a 4x4 real symmetric matrix with smallest eigenvalue."""
    A = [[float(M[r][c]) for c in range(4)] for r in range(4)]
    V = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]

    for _ in range(max_sweeps):
        # Find largest off-diagonal element
        p, q, max_val = 0, 1, 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                v = abs(A[i][j])
                if v > max_val:
                    max_val, p, q = v, i, j
        if max_val < 1e-14:
            break
        app, aqq, apq = A[p][p], A[q][q], A[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        A[p][p] = app - t * apq
        A[q][q] = aqq + t * apq
        A[p][q] = 0.0
        A[q][p] = 0.0
        for r in range(4):
            if r != p and r != q:
                arp, arq = A[r][p], A[r][q]
                A[r][p] = A[p][r] = c * arp - s * arq
                A[r][q] = A[q][r] = s * arp + c * arq
        for r in range(4):
            vrp, vrq = V[r][p], V[r][q]
            V[r][p] = c * vrp - s * vrq
            V[r][q] = s * vrp + c * vrq

    min_idx = min(range(4), key=lambda i: A[i][i])
    return [V[r][min_idx] for r in range(4)]


def _solve_3x3(A: List[List[float]], b: List[float]) -> Optional[Vec3]:
    """Solve 3x3 linear system A x = b via Gaussian elimination with partial pivoting."""
    M = [[A[r][c] for c in range(3)] + [b[r]] for r in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, 4):
            M[col][j] /= d
        for r in range(3):
            if r != col:
                f = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= f * M[col][j]
    return (M[0][3], M[1][3], M[2][3])


def _dlt_triangulate(
    cameras: Sequence[Camera3D],
    obs: Sequence[Vec2],
    weights: Sequence[float],
) -> Vec3:
    """Weighted Direct Linear Transform (DLT) triangulation in normalized coordinates."""
    ata = [[0.0] * 4 for _ in range(4)]
    for cam, (u, v), w in zip(cameras, obs, weights):
        P = cam.projection_matrix()
        # Normalize rows by focal length so errors are balanced across cameras
        inv_fx = 1.0 / max(1.0, cam.fx)
        inv_fy = 1.0 / max(1.0, cam.fy)
        r0 = [(u * P[2][j] - P[0][j]) * inv_fx for j in range(4)]
        r1 = [(v * P[2][j] - P[1][j]) * inv_fy for j in range(4)]
        ww = max(1e-6, float(w))
        for row in (r0, r1):
            for i in range(4):
                ri = row[i] * ww
                for j in range(4):
                    ata[i][j] += ri * row[j]

    h = _jacobi_smallest_eigenvector_4x4(ata)
    w_h = h[3] if abs(h[3]) > 1e-12 else 1e-12
    return (h[0] / w_h, h[1] / w_h, h[2] / w_h)


def _refine_lm(
    x0: Vec3,
    cameras: Sequence[Camera3D],
    obs: Sequence[Vec2],
    weights: Sequence[float],
    iterations: int = 10,
) -> Vec3:
    """Levenberg-Marquardt nonlinear refinement minimizing weighted pixel reprojection error."""
    x, y, z = x0
    lam = 1e-3

    def _cost(pt: Vec3) -> float:
        total = 0.0
        for cam, (u, v), w in zip(cameras, obs, weights):
            pu, pv, zc = cam.project(pt)
            if zc <= 1e-4:
                return 1e18
            total += w * ((pu - u) ** 2 + (pv - v) ** 2)
        return total

    cur_cost = _cost((x, y, z))
    for _ in range(iterations):
        jtj = [[0.0] * 3 for _ in range(3)]
        jtr = [0.0, 0.0, 0.0]
        for cam, (u, v), w in zip(cameras, obs, weights):
            xc, yc, zc = cam.world_to_cam((x, y, z))
            if zc <= 1e-4:
                continue
            inv_z = 1.0 / zc
            inv_z2 = inv_z * inv_z
            pu = cam.fx * xc * inv_z + cam.cx
            pv = cam.fy * yc * inv_z + cam.cy
            ru = pu - u
            rv = pv - v

            r0, r1, r2 = cam.R
            # du/dX = fx * (r0 / zc - xc * r2 / zc^2)
            ju = [cam.fx * (r0[k] * inv_z - xc * r2[k] * inv_z2) for k in range(3)]
            jv = [cam.fy * (r1[k] * inv_z - yc * r2[k] * inv_z2) for k in range(3)]

            for i in range(3):
                jtr[i] += w * (ju[i] * ru + jv[i] * rv)
                for j in range(3):
                    jtj[i][j] += w * (ju[i] * ju[j] + jv[i] * jv[j])

        damped = [
            [jtj[i][j] + (lam * (1.0 + jtj[i][i]) if i == j else 0.0) for j in range(3)]
            for i in range(3)
        ]
        step = _solve_3x3(damped, [-jtr[0], -jtr[1], -jtr[2]])
        if step is None:
            lam *= 10.0
            continue
        cand = (x + step[0], y + step[1], z + step[2])
        cand_cost = _cost(cand)
        if cand_cost < cur_cost:
            x, y, z = cand
            if cur_cost - cand_cost < 1e-10:
                break
            cur_cost = cand_cost
            lam = max(1e-6, lam * 0.3)
        else:
            lam *= 5.0
    return (x, y, z)


def _max_parallax_deg(pt: Vec3, cameras: Sequence[Camera3D]) -> float:
    rays = [_vunit(_vsub(pt, c.camera_center())) for c in cameras]
    best = 0.0
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            cos_a = max(-1.0, min(1.0, _vdot(rays[i], rays[j])))
            ang = math.degrees(math.acos(cos_a))
            if ang > best:
                best = ang
    return best


def triangulate_point(
    cameras: Sequence[Camera3D],
    observations: Sequence[Vec2],
    *,
    weights: Optional[Sequence[float]] = None,
    refine_iters: int = 10,
    max_reproj_px: float = 25.0,
) -> dict:
    """Triangulate a single 3D point from >= 2 camera observations with outlier guard."""
    if len(cameras) != len(observations) or len(cameras) < 2:
        raise ValueError("triangulate_point requires >= 2 matching cameras and observations")
    ws = [float(w) for w in weights] if weights is not None else [1.0] * len(cameras)

    def _solve_subset(idxs: Sequence[int]) -> Tuple[Vec3, List[float], float, bool]:
        sub_c = [cameras[i] for i in idxs]
        sub_o = [observations[i] for i in idxs]
        sub_w = [ws[i] for i in idxs]
        pt0 = _dlt_triangulate(sub_c, sub_o, sub_w)
        pt = _refine_lm(pt0, sub_c, sub_o, sub_w, iterations=refine_iters) if refine_iters > 0 else pt0
        errs: List[float] = []
        cheir = True
        for cam, (u, v) in zip(sub_c, sub_o):
            pu, pv, zc = cam.project(pt)
            if zc <= 0.0:
                cheir = False
            errs.append(math.hypot(pu - u, pv - v))
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        return pt, errs, rms, cheir

    all_idxs = list(range(len(cameras)))
    pt, errs, rms, cheir = _solve_subset(all_idxs)
    used_idxs = all_idxs

    # Leave-one-out outlier rejection when >= 3 views and RMS exceeds threshold
    if len(cameras) >= 3 and rms > max_reproj_px:
        best_res = (rms, pt, errs, cheir, used_idxs)
        for drop in range(len(cameras)):
            sub = [i for i in all_idxs if i != drop]
            spt, serrs, srms, scheir = _solve_subset(sub)
            if scheir and srms < best_res[0] * 0.5:
                best_res = (srms, spt, serrs, scheir, sub)
        rms, pt, errs, cheir, used_idxs = best_res

    used_cams = [cameras[i] for i in used_idxs]
    angle_deg = _max_parallax_deg(pt, used_cams)
    triangulated_ok = bool(cheir and len(used_idxs) >= 2 and angle_deg >= 5.0)
    return {
        "xyz": (round(pt[0], 6), round(pt[1], 6), round(pt[2], 6)),
        "reproj_error_px": round(rms, 4),
        "per_view_error_px": [round(e, 4) for e in errs],
        "triangulation_angle_deg": round(angle_deg, 2),
        "n_views": len(used_idxs),
        "inlier_views": used_idxs,
        "cheirality_ok": cheir,
        "state": OBSERVED if triangulated_ok else PREDICTED,
    }


def triangulate_skeletons(
    cameras: Sequence[Camera3D],
    skeletons: Sequence[Skeleton],
    *,
    min_confidence: float = 0.25,
    max_reproj_px: float = 25.0,
) -> dict:
    """Triangulate multi-view 2D `Skeleton` observations into a metric 3D `depth_result`."""
    if len(cameras) != len(skeletons) or len(cameras) < 2:
        raise ValueError("triangulate_skeletons requires >= 2 matching cameras and skeletons")

    all_joint_names = sorted({
        jname for sk in skeletons for jname in sk.joints.keys()
    })

    joints_3d: Dict[str, dict] = {}
    reproj_errors: List[float] = []
    angles: List[float] = []
    triangulated_count = 0

    for jname in all_joint_names:
        obs_cams: List[Camera3D] = []
        obs_pts: List[Vec2] = []
        obs_ws: List[float] = []
        for cam, sk in zip(cameras, skeletons):
            j = sk.joints.get(jname)
            if j is None:
                continue
            conf = float(j.confidence)
            if conf < min_confidence:
                continue
            # Prefer observed 2D joints; downweight predicted 2D joints
            w = conf * (1.0 if j.state == OBSERVED else 0.35)
            obs_cams.append(cam)
            obs_pts.append((float(j.x), float(j.y)))
            obs_ws.append(w)

        if len(obs_cams) >= 2:
            res = triangulate_point(
                obs_cams, obs_pts, weights=obs_ws, max_reproj_px=max_reproj_px
            )
            x, y, z = res["xyz"]
            joints_3d[jname] = {
                "x": x, "y": y, "z": z,
                "state": res["state"],
                "z_state": res["state"],
                "reproj_error_px": res["reproj_error_px"],
                "triangulation_angle_deg": res["triangulation_angle_deg"],
                "n_views": res["n_views"],
                "basis": "multi_view_dlt_lm_triangulation",
            }
            if res["state"] == OBSERVED:
                triangulated_count += 1
                reproj_errors.append(res["reproj_error_px"])
                angles.append(res["triangulation_angle_deg"])

    # Fallback for single-view or occluded joints via aligned monocular depth (meters)
    mono = depth.estimate(skeletons[0])
    mono_j = mono.get("joints_m") or {}
    # Compute root offset between triangulated and monocular pelvis/hips if available
    offset = (0.0, 0.0, 0.0)
    common = [jn for jn in joints_3d if jn in mono_j and joints_3d[jn]["state"] == OBSERVED]
    if common:
        dx = sum(joints_3d[jn]["x"] - mono_j[jn]["x"] for jn in common) / len(common)
        dy = sum(joints_3d[jn]["y"] - mono_j[jn]["y"] for jn in common) / len(common)
        dz = sum(joints_3d[jn]["z"] - mono_j[jn]["z"] for jn in common) / len(common)
        offset = (dx, dy, dz)

    predicted_count = 0
    for jname, mj in mono_j.items():
        if jname not in joints_3d:
            joints_3d[jname] = {
                "x": round(mj["x"] + offset[0], 6),
                "y": round(mj["y"] + offset[1], 6),
                "z": round(mj["z"] + offset[2], 6),
                "state": PREDICTED,
                "z_state": PREDICTED,
                "n_views": 1,
                "basis": "monocular_fallback_aligned_to_triangulated_root",
            }
            predicted_count += 1

    mean_reproj = (sum(reproj_errors) / len(reproj_errors)) if reproj_errors else 0.0
    mean_angle = (sum(angles) / len(angles)) if angles else 0.0

    return {
        "schema": "slice.multiview3d/1.0",
        "method": "multi_view_dlt_lm_triangulation",
        "state": OBSERVED if triangulated_count >= 4 else PREDICTED,
        "z_state": OBSERVED if triangulated_count >= 4 else PREDICTED,
        "n_views": len(cameras),
        "triangulated_count": triangulated_count,
        "predicted_count": predicted_count,
        "mean_reproj_error_px": round(mean_reproj, 4),
        "mean_triangulation_angle_deg": round(mean_angle, 2),
        "cameras": [c.to_dict() for c in cameras],
        "joints_m": joints_3d,
        "joints_3d": joints_3d,
        "basis": (
            f"multi-view DLT + Levenberg-Marquardt triangulation across {len(cameras)} views "
            f"({triangulated_count} triangulated, {predicted_count} monocular fallback)"
        ),
    }


def fit_multiview(
    cameras: Sequence[Camera3D],
    skeletons: Sequence[Skeleton],
    *,
    template: Optional[dict] = None,
    model: Optional[str] = None,
    iterations: int = 12,
    min_confidence: float = 0.25,
    max_reproj_px: float = 25.0,
) -> dict:
    """Triangulate multi-view skeletons and fit SMPL-24 θ/β directly to metric 3D joints."""
    mv = triangulate_skeletons(
        cameras, skeletons,
        min_confidence=min_confidence,
        max_reproj_px=max_reproj_px,
    )
    fit = smpl.fit(
        skeletons[0],
        depth_result=mv,
        template=template,
        model=model,
        iterations=iterations,
    )
    fit["multiview"] = {
        "schema": mv["schema"],
        "n_views": mv["n_views"],
        "triangulated_count": mv["triangulated_count"],
        "predicted_count": mv["predicted_count"],
        "mean_reproj_error_px": mv["mean_reproj_error_px"],
        "mean_triangulation_angle_deg": mv["mean_triangulation_angle_deg"],
        "cameras": mv["cameras"],
    }
    return fit
