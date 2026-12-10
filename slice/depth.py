"""Monocular 3D depth estimation — geometric foreshortening & pluggable port.

Unlike `slice.lift` (which only assigns a flat side-view offset), this
module implements a true geometric monocular 3D estimator based on
Taylor (2000), *Reconstruction of Articulated Objects from Point
Correspondences in a Single Uncalibrated Image*:

    For each bone (parent -> child) with expected 3D anatomical length L_3d
    and projected 2D length L_2d:

        |dz| = sqrt(max(0, L_3d^2 - L_2d^2))

    Because a single 2D image cannot directly measure depth or resolve
    orthographic reflection ambiguity (+dz vs -dz), every estimated z value
    is tagged `z_state = "predicted"` with explicit `z_basis`,
    `z_uncertainty_px`, and `sign_ambiguous` flags.

A pluggable `DepthEstimator` port is provided so learned monocular depth
models (e.g., MiDaS, Depth Anything, VideoPose3D) can be swapped in via
the same interface without changing downstream callers (`slice.smpl`,
`slice.mesh`).

Coordinate conventions:
- Image-aligned 3D (`joints`): x right (px), y down (px), z out of image
  plane (px; +z toward camera, -z away from camera), pelvis at z = 0.
- Metric 3D (`joints_m`): pelvis-centered, Y-up, right-handed metres
  (+X right, +Y up, +Z toward camera).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from . import horizon, scale
from .anatomy import BODY_MODELS, DEFAULT_MODEL
from .bitmap import Bitmap
from .landmarks import PARENT, ROOT
from .skeleton import OBSERVED, PREDICTED, Skeleton

# Assumed standing heights (metres) when converting normalized body-height
# units to metres if head-prior scale is unavailable.
DEFAULT_HEIGHT_M: Dict[str, float] = {
    "adult": 1.70,
    "child": 1.20,
    "deformed": 1.00,
}

# Kinematic traversal order from pelvis outward (parent always before child).
_KINEMATIC_ORDER: Tuple[str, ...] = (
    "pelvis",
    "chest",
    "neck",
    "head",
    "shoulder_l",
    "elbow_l",
    "wrist_l",
    "shoulder_r",
    "elbow_r",
    "wrist_r",
    "hip_l",
    "knee_l",
    "ankle_l",
    "foot_l",
    "hip_r",
    "knee_r",
    "ankle_r",
    "foot_r",
)

# Anatomical 3D bone-length fractions of total body height `H`, derived
# from `BODY_MODELS` ratios.
def _bone_ratio(parent: str, child: str, prior: dict) -> float:
    torso = prior["torso_ratio"]
    head = prior["head_ratio"]
    shoulder_half = prior["shoulder_ratio"] / 2.0
    hip_half = prior["hip_ratio"] / 2.0
    table = {
        ("pelvis", "chest"): torso * 0.62,
        ("chest", "neck"): torso * 0.38,
        ("neck", "head"): head * 0.72,
        ("neck", "shoulder_l"): shoulder_half,
        ("neck", "shoulder_r"): shoulder_half,
        ("shoulder_l", "elbow_l"): prior["upper_arm_ratio"],
        ("shoulder_r", "elbow_r"): prior["upper_arm_ratio"],
        ("elbow_l", "wrist_l"): prior["forearm_ratio"],
        ("elbow_r", "wrist_r"): prior["forearm_ratio"],
        ("pelvis", "hip_l"): hip_half,
        ("pelvis", "hip_r"): hip_half,
        ("hip_l", "knee_l"): prior["thigh_ratio"],
        ("hip_r", "knee_r"): prior["thigh_ratio"],
        ("knee_l", "ankle_l"): prior["shin_ratio"],
        ("knee_r", "ankle_r"): prior["shin_ratio"],
        ("ankle_l", "foot_l"): head * 0.55,
        ("ankle_r", "foot_r"): head * 0.55,
    }
    return table.get((parent, child), 0.10)


class DepthEstimator:
    """Port: anything that lifts a 2D Skeleton into 3D coordinates."""

    name = "base"
    version = "0"

    def estimate(
        self,
        skel: Skeleton,
        *,
        bitmap: Optional[Bitmap] = None,
        model: Optional[str] = None,
    ) -> dict:
        raise NotImplementedError


def _obs_dist(skel: Skeleton, a: str, b: str) -> Optional[float]:
    ja, jb = skel.joints.get(a), skel.joints.get(b)
    if ja is None or jb is None:
        return None
    if ja.state != OBSERVED or jb.state != OBSERVED:
        return None
    d = math.hypot(jb.x - ja.x, jb.y - ja.y)
    return d if d > 1e-6 else None


def _any_dist(skel: Skeleton, a: str, b: str) -> Optional[float]:
    ja, jb = skel.joints.get(a), skel.joints.get(b)
    if ja is None or jb is None:
        return None
    d = math.hypot(jb.x - ja.x, jb.y - ja.y)
    return d if d > 1e-6 else None


def _estimate_body_height_px(
    skel: Skeleton, prior: dict
) -> Tuple[Optional[float], str]:
    """Estimate unforeshortened body height H (px) from observed limbs.

    Under orthographic projection every 2D segment length L_2d satisfies
    L_2d <= L_3d = ratio * H, so H >= L_2d / ratio. Taking the upper
    envelope (robust max / 80th-percentile of observed vertical/limb
    ratios) recovers the true scale even when some limbs are foreshortened.
    Falls back to predicted joints only when no observed pair exists.
    """
    candidates_obs: List[float] = []
    candidates_all: List[float] = []

    # Direct full-body vertical span (head to ankles/feet) when upright
    head_p = skel.joints.get("head")
    foot_ys = [
        skel.joints[n].y
        for n in ("foot_l", "foot_r", "ankle_l", "ankle_r")
        if n in skel.joints
    ]
    if head_p and foot_ys:
        span = max(foot_ys) - head_p.y
        if span > 4.0:
            # head centroid to feet is ~0.93 of vertex-to-sole height
            est_h = span / 0.93
            any_obs_foot = any(
                skel.joints[n].state == OBSERVED
                for n in ("foot_l", "foot_r", "ankle_l", "ankle_r")
                if n in skel.joints
            )
            if head_p.state == OBSERVED and any_obs_foot:
                candidates_obs.append(est_h)
            candidates_all.append(est_h)

    # Torso (neck -> pelvis) is rarely severely foreshortened in upright poses
    for a, b, ratio in (
        ("neck", "pelvis", prior["torso_ratio"]),
        ("shoulder_l", "shoulder_r", prior["shoulder_ratio"]),
        ("hip_l", "hip_r", prior["hip_ratio"]),
        ("hip_l", "knee_l", prior["thigh_ratio"]),
        ("hip_r", "knee_r", prior["thigh_ratio"]),
        ("knee_l", "ankle_l", prior["shin_ratio"]),
        ("knee_r", "ankle_r", prior["shin_ratio"]),
        ("shoulder_l", "elbow_l", prior["upper_arm_ratio"]),
        ("shoulder_r", "elbow_r", prior["upper_arm_ratio"]),
        ("elbow_l", "wrist_l", prior["forearm_ratio"]),
        ("elbow_r", "wrist_r", prior["forearm_ratio"]),
    ):
        if ratio <= 0:
            continue
        d_obs = _obs_dist(skel, a, b)
        if d_obs is not None:
            candidates_obs.append(d_obs / ratio)
        d_any = _any_dist(skel, a, b)
        if d_any is not None:
            candidates_all.append(d_any / ratio)

    if candidates_obs:
        candidates_obs.sort()
        # Median is robust both to a couple of foreshortened limbs and to
        # stylized/long limbs that would otherwise inflate body height and
        # create phantom foreshortening on the torso and legs.
        idx = len(candidates_obs) // 2
        return candidates_obs[idx], "observed_bone_median"
    if candidates_all:
        candidates_all.sort()
        idx = len(candidates_all) // 2
        return candidates_all[idx], "predicted_bone_median"
    return None, "insufficient_joints"


def _estimate_yaw_deg(
    skel: Skeleton, body_h: float, prior: dict
) -> Tuple[float, str]:
    """Estimate body yaw around vertical axis (deg; 0=front, ±90=profile).

    Uses observed shoulder/hip horizontal foreshortening:
        cos(yaw) = clamp(width_2d / width_3d, 0, 1)
    Sign comes from `skel.orientation["facing"]` / `side`:
        positive yaw = left flank closer (+z), right flank farther (-z)
        negative yaw = right flank closer (+z), left flank farther (-z)
    """
    ori = skel.orientation or {}
    facing = ori.get("facing", "unknown")

    ratios: List[float] = []
    for a, b, key in (
        ("shoulder_l", "shoulder_r", "shoulder_ratio"),
        ("hip_l", "hip_r", "hip_ratio"),
    ):
        ja, jb = skel.joints.get(a), skel.joints.get(b)
        if ja and jb and ja.state == OBSERVED and jb.state == OBSERVED:
            w2d = abs(jb.x - ja.x)
            w3d = prior[key] * body_h
            if w3d > 1e-6:
                ratios.append(min(1.0, w2d / w3d))

    if facing in ("left", "right", "side"):
        # Profile view: clamp yaw to at least 60 deg even if width is noisy
        if ratios:
            cos_y = min(ratios)
            mag = max(60.0, math.degrees(math.acos(max(0.0, min(1.0, cos_y)))))
        else:
            mag = 80.0
        sign = 1.0 if (facing == "right" or ori.get("side") == "left") else -1.0
        return round(sign * mag, 2), "facing_and_width_foreshortening"

    if facing == "three-quarter":
        if ratios:
            cos_y = sum(ratios) / len(ratios)
            mag = max(25.0, min(65.0, math.degrees(math.acos(max(0.0, min(1.0, cos_y))))))
        else:
            mag = 40.0
        sign = 1.0 if ori.get("side", "left") == "left" else -1.0
        return round(sign * mag, 2), "three_quarter_foreshortening"

    if facing == "front" and ori.get("symmetry", 0.0) >= 0.85:
        return 0.0, "front_planar"

    if ratios:
        cos_y = sum(ratios) / len(ratios)
        if cos_y < 0.88:
            mag = math.degrees(math.acos(max(0.0, min(1.0, cos_y))))
            # Front/unknown with narrowed shoulders: ambiguous yaw sign
            sign = 1.0 if ori.get("side", "left") == "left" else -1.0
            return round(sign * mag, 2), "shoulder_hip_foreshortening"

    return 0.0, "front_planar"


def _choose_dz_sign(
    parent: str,
    child: str,
    yaw_rad: float,
    facing: str,
    depth_hint: str,
) -> Tuple[float, str, bool]:
    """Choose +1 (toward camera) or -1 (away from camera) for foreshortened dz.

    Returns (sign, basis, sign_ambiguous).
    """
    # Lateral torso attachments (shoulders, hips): governed by body yaw
    if child in ("shoulder_l", "hip_l"):
        if abs(yaw_rad) > math.radians(10.0):
            return (1.0 if yaw_rad > 0 else -1.0), "body_yaw", False
        return 1.0, "foreshortening_prior", True
    if child in ("shoulder_r", "hip_r"):
        if abs(yaw_rad) > math.radians(10.0):
            return (-1.0 if yaw_rad > 0 else 1.0), "body_yaw", False
        return -1.0, "foreshortening_prior", True

    # Feet: point forward (+z in front view, or toward facing direction)
    if child in ("foot_l", "foot_r"):
        if depth_hint == "left_closer" and child == "foot_l":
            return 1.0, "horizon_ground_cue", False
        if depth_hint == "right_closer" and child == "foot_r":
            return 1.0, "horizon_ground_cue", False
        return 1.0, "anatomical_foot_forward", False

    # Forearms: elbows anatomically flex anteriorly (toward front/camera)
    if child in ("wrist_l", "wrist_r"):
        return 1.0, "anatomical_elbow_flexion", True

    # Shins: knees anatomically flex posteriorly (away from camera in front view)
    if child in ("ankle_l", "ankle_r"):
        if depth_hint == "left_closer" and child == "ankle_l":
            return 1.0, "horizon_ground_cue", True
        if depth_hint == "right_closer" and child == "ankle_r":
            return 1.0, "horizon_ground_cue", True
        return -1.0, "anatomical_knee_flexion", True

    # Thighs: hip flexion lifts knee forward (+z)
    if child in ("knee_l", "knee_r"):
        if depth_hint == "left_closer" and child == "knee_l":
            return 1.0, "horizon_ground_cue", True
        if depth_hint == "right_closer" and child == "knee_r":
            return 1.0, "horizon_ground_cue", True
        return 1.0, "anatomical_hip_flexion", True

    # Upper arms: shoulders flex anteriorly more often than posteriorly
    if child in ("elbow_l", "elbow_r"):
        if abs(yaw_rad) > math.radians(30.0):
            is_left = child.endswith("_l")
            sign = (1.0 if yaw_rad > 0 else -1.0) if is_left else (-1.0 if yaw_rad > 0 else 1.0)
            return sign, "body_yaw", True
        return 1.0, "anatomical_shoulder_flexion", True

    # Spine / head: slight forward lean when foreshortened
    if child in ("chest", "neck", "head"):
        return 1.0, "foreshortening_prior", True

    return 1.0, "foreshortening_prior", True


class GeometricDepthEstimator(DepthEstimator):
    """Monocular 3D depth estimator using Taylor (2000) foreshortening."""

    name = "geometric_foreshortening"
    version = "1.0"

    def estimate(
        self,
        skel: Skeleton,
        *,
        bitmap: Optional[Bitmap] = None,
        model: Optional[str] = None,
    ) -> dict:
        model_name = model or (skel.body_model or {}).get("name") or DEFAULT_MODEL
        prior = BODY_MODELS.get(model_name, BODY_MODELS[DEFAULT_MODEL])
        ori = skel.orientation or {}
        facing = ori.get("facing", "unknown")

        if not skel.joints:
            return {
                "estimator": self.name,
                "version": self.version,
                "model": model_name,
                "state": PREDICTED,
                "basis": "no joints available for monocular depth estimation",
                "body_height_px": None,
                "px_per_m": None,
                "camera_yaw_deg": 0.0,
                "camera_roll_deg": None,
                "depth_spread_px": 0.0,
                "reprojection_error_px": 0.0,
                "joints": {},
                "joints_m": {},
            }

        body_h, scale_basis = _estimate_body_height_px(skel, prior)
        if body_h is None or body_h < 1e-6:
            body_h = float(max(skel.image_height, 1))
            scale_basis = "image_height_fallback"

        yaw_deg, yaw_basis = _estimate_yaw_deg(skel, body_h, prior)
        yaw_rad = math.radians(yaw_deg)

        hor = horizon.estimate(skel)
        depth_hint = hor.get("depth_hint", "unknown")
        roll_deg = hor.get("roll_deg")

        # Metric scale: prefer head-prior px/cm if observed, else body_h / default height
        cal = scale.calibrate(skel, model=model_name)
        ppcm = cal.get("px_per_cm")
        if ppcm and ppcm > 0:
            px_per_m = ppcm * 100.0
            metric_basis = "head_prior_scale"
        else:
            px_per_m = body_h / DEFAULT_HEIGHT_M.get(model_name, 1.70)
            metric_basis = f"assumed_height_{DEFAULT_HEIGHT_M.get(model_name, 1.70):.2f}m"

        # Anchor origin at pelvis (or centroid of present joints if pelvis missing)
        if ROOT in skel.joints:
            ox, oy = skel.joints[ROOT].x, skel.joints[ROOT].y
        else:
            ox = sum(j.x for j in skel.joints.values()) / len(skel.joints)
            oy = sum(j.y for j in skel.joints.values()) / len(skel.joints)

        z_map: Dict[str, float] = {}
        meta_map: Dict[str, Tuple[str, float, bool, float]] = {}

        if ROOT in skel.joints:
            z_map[ROOT] = 0.0
            meta_map[ROOT] = ("root_origin", 0.0, False, 0.0)

        for name in _KINEMATIC_ORDER:
            if name == ROOT or name not in skel.joints:
                continue
            j = skel.joints[name]
            # Find nearest present ancestor in kinematic tree
            parent = PARENT.get(name)
            while parent is not None and parent not in z_map:
                parent = PARENT.get(parent)
            if parent is None:
                z_map[name] = 0.0
                meta_map[name] = ("unparented_origin", 0.0, True, 0.0)
                continue

            pj = skel.joints[parent]
            l2d = math.hypot(j.x - pj.x, j.y - pj.y)
            l3d = _bone_ratio(parent, name, prior) * body_h

            # For shoulders/hips under detected body yaw, enforce yaw-consistent depth
            if name in ("shoulder_l", "shoulder_r", "hip_l", "hip_r") and abs(yaw_rad) > math.radians(10.0):
                yaw_dz = l3d * math.sin(abs(yaw_rad))
                fore_dz = math.sqrt(max(0.0, l3d * l3d - l2d * l2d))
                dz_mag = max(yaw_dz, fore_dz)
            else:
                dz_mag = math.sqrt(max(0.0, l3d * l3d - l2d * l2d))

            if dz_mag < 1e-3:
                z_map[name] = z_map[parent]
                meta_map[name] = ("no_foreshortening", 0.0, False, 0.0)
            else:
                sign, basis, ambiguous = _choose_dz_sign(
                    parent, name, yaw_rad, facing, depth_hint
                )
                foreshortening = max(0.0, min(1.0, 1.0 - (l2d / l3d) if l3d > 1e-6 else 0.0))
                z_map[name] = z_map[parent] + sign * dz_mag
                meta_map[name] = (basis, dz_mag, ambiguous, foreshortening)

        # Include derived "spine" midpoint if present
        if "spine" in skel.joints and "spine" not in z_map:
            if "pelvis" in z_map and "chest" in z_map:
                z_map["spine"] = 0.5 * (z_map["pelvis"] + z_map["chest"])
                meta_map["spine"] = ("interpolated_pelvis_chest", 0.0, False, 0.0)
            else:
                z_map["spine"] = 0.0
                meta_map["spine"] = ("no_foreshortening", 0.0, False, 0.0)

        # Any remaining joints not in _KINEMATIC_ORDER
        for name in skel.joints:
            if name not in z_map:
                z_map[name] = 0.0
                meta_map[name] = ("no_foreshortening", 0.0, False, 0.0)

        joints_px: Dict[str, dict] = {}
        joints_m: Dict[str, dict] = {}
        reproj_errs: List[float] = []

        for name, j in skel.joints.items():
            z = z_map[name]
            z_basis, unc, ambiguous, fore = meta_map[name]
            joints_px[name] = {
                "x": round(j.x, 3),
                "y": round(j.y, 3),
                "z": round(z, 3),
                "xy_state": j.state,
                "z_state": PREDICTED,
                "confidence": round(j.confidence, 3),
                "z_basis": z_basis,
                "z_uncertainty_px": round(unc, 3),
                "sign_ambiguous": ambiguous,
                "foreshortening": round(fore, 3),
            }
            xm = (j.x - ox) / px_per_m
            ym = -(j.y - oy) / px_per_m
            zm = z / px_per_m
            joints_m[name] = {
                "x": round(xm, 5),
                "y": round(ym, 5),
                "z": round(zm, 5),
                "xy_state": j.state,
                "z_state": PREDICTED,
                "confidence": round(j.confidence, 3),
                "z_basis": z_basis,
                "z_uncertainty_m": round(unc / px_per_m, 5),
                "sign_ambiguous": ambiguous,
            }
            # Orthographic reprojection back to image plane
            rx = ox + xm * px_per_m
            ry = oy - ym * px_per_m
            reproj_errs.append(math.hypot(rx - j.x, ry - j.y))

        zs = list(z_map.values())
        spread = (max(zs) - min(zs)) if zs else 0.0
        mean_reproj = (sum(reproj_errs) / len(reproj_errs)) if reproj_errs else 0.0

        return {
            "estimator": self.name,
            "version": self.version,
            "model": model_name,
            "state": PREDICTED,
            "basis": (
                f"orthographic foreshortening ({scale_basis}); "
                f"yaw via {yaw_basis}; metric scale via {metric_basis}"
            ),
            "body_height_px": round(body_h, 2),
            "px_per_m": round(px_per_m, 3),
            "camera_yaw_deg": yaw_deg,
            "camera_roll_deg": roll_deg,
            "depth_spread_px": round(spread, 3),
            "depth_spread_m": round(spread / px_per_m, 5),
            "reprojection_error_px": round(mean_reproj, 6),
            "joints": joints_px,
            "joints_m": joints_m,
        }


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


# Largest finite float32 value. Metric joint coordinates in a depth
# result feed SMPL fitting, whose outputs are stored as float32, so a
# finite double beyond this range only overflows later (the fit's
# squared-error arithmetic already returns inf well before it).
# Mirrors the same guard in smpl._is_float32_number (smpl imports
# depth, so the helper cannot be shared from there).
_FLOAT32_MAX = 3.4028234663852886e38  # (2 - 2**-23) * 2**127


def _is_float32_number(value: object) -> bool:
    return _is_finite_number(value) and abs(value) <= _FLOAT32_MAX


def validate_depth_result(result: dict) -> None:
    """Check a caller-supplied depth result dict against the invariants
    `estimate` guarantees, raising ValueError on any violation.

    A depth result handed straight to `smpl.fit` or the texture bake
    bypasses `estimate`, and the consumers themselves do not defend
    against a malformed dict — mostly they fail *silently* on one: a
    NaN or infinite joint coordinate propagates through the fit into
    a NaN `transl` and NaN `joints_3d` presented as a normal result,
    a huge coordinate turns `fit_error_m` into inf, a non-finite
    `px_per_m` silently drops or corrupts the reprojection error,
    and a missing key or a non-dict entry escapes as a bare KeyError /
    TypeError / AttributeError. Each check below mirrors what the
    producers emit: `joints_m` maps joint names to entries carrying
    finite float32-range `x`/`y`/`z` metric coordinates, an optional
    finite `confidence`, and an optional string `xy_state` (the two
    optional fields are the ones `smpl.fit` reads with defaults —
    the multi-view producer omits both). `px_per_m` is optional (the
    multi-view producer omits it) but must be a finite number when
    present. Nothing is repaired and the dict is not mutated.
    """
    if not isinstance(result, dict):
        raise ValueError(
            "depth_result must be a dict as produced by depth.estimate"
        )
    if "joints_m" not in result:
        raise ValueError("depth_result is missing required key 'joints_m'")
    joints_m = result["joints_m"]
    if not isinstance(joints_m, dict):
        raise ValueError("'joints_m' must be a dict of joint entries")
    for name, entry in joints_m.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"'joints_m[{name}]' must be a dict with x/y/z coordinates"
            )
        for axis in ("x", "y", "z"):
            if axis not in entry:
                raise ValueError(
                    f"'joints_m[{name}]' is missing required key '{axis}'"
                )
            if not _is_float32_number(entry[axis]):
                raise ValueError(
                    f"'joints_m[{name}][{axis}]' must be a finite number "
                    "within the float32 range"
                )
        if "confidence" in entry and not _is_finite_number(entry["confidence"]):
            raise ValueError(
                f"'joints_m[{name}][confidence]' must be a finite number"
            )
        if "xy_state" in entry and not isinstance(entry["xy_state"], str):
            raise ValueError(f"'joints_m[{name}][xy_state]' must be a string")
    px_per_m = result.get("px_per_m")
    if px_per_m is not None and not _is_finite_number(px_per_m):
        raise ValueError("'px_per_m' must be a finite number")


def estimate(
    skel: Skeleton,
    *,
    estimator: Optional[DepthEstimator] = None,
    bitmap: Optional[Bitmap] = None,
    model: Optional[str] = None,
) -> dict:
    """Convenience entry point: run a DepthEstimator (default geometric)."""
    est = estimator or GeometricDepthEstimator()
    return est.estimate(skel, bitmap=bitmap, model=model)
