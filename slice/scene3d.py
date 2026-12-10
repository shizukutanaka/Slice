"""Multi-person 3D metric scene reconstruction and combined export.

Places multiple 2D-detected people from the same image frame into a shared
right-handed Y-up metric 3D scene (meters):

  1. Per-person monocular 3D depth (`depth.estimate`) and SMPL-24 θ/β fitting
     (`smpl.fit`).
  2. Monocular pinhole relative depth-from-scale:
       f_px   = focal_factor * max(frame_width, frame_height)
       Z_cam  = f_px / max(1.0, px_per_m)
       X_w    = (u_pelvis - frame_width / 2) * Z_cam / f_px
       Z_w    = mean(Z_cam) - Z_cam   (+Z toward camera, right-handed Y-up)
  3. Ground-plane contact alignment (`min_y == ground_y`).
  4. Non-overlap XZ separation guard (`min_separation_m`).

Honesty contract
----------------
World positions, relative depths, ground-plane alignment, and skinned meshes
are inferred from a single 2D image and are explicitly tagged
`state = "predicted"` with full provenance `basis`.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import anim3d, depth, mesh, smpl, softbody
from .skeleton import PREDICTED, Skeleton

_PERSON_PALETTE: Tuple[Tuple[float, float, float, float], ...] = (
    (0.46, 0.68, 0.88, 1.0),  # steel blue
    (0.86, 0.56, 0.42, 1.0),  # terracotta
    (0.50, 0.78, 0.62, 1.0),  # sage green
    (0.76, 0.62, 0.86, 1.0),  # lavender
    (0.86, 0.76, 0.44, 1.0),  # ochre
    (0.52, 0.78, 0.84, 1.0),  # teal
)


def _fk_for(fit_res: dict, template: Optional[dict] = None) -> dict:
    # A caller-supplied template bypasses load_template; check it at
    # this funnel like the other template consumers do, instead of
    # picking keys individually — a partial dict silently mixed the
    # caller's half with the built-in defaults, and malformed contents
    # (NaN joints, a short point list) propagated into the FK result
    # or escaped as a bare IndexError. Both call sites happen to pass
    # the dict through smpl.fit / mesh.build_mesh first, which check
    # it incidentally, but the helper does not rely on that ordering.
    kw = {}
    if template:
        smpl.validate_template_dict(template)
        kw["j_template"] = template["j_template"]
        kw["j_shapedirs"] = template["j_shapedirs"]
    return smpl.forward_kinematics(
        fit_res["betas"], fit_res["thetas"], fit_res["transl"], **kw
    )


def _pelvis_u_px(skel: Skeleton) -> float:
    """Horizontal center of a skeleton in image pixels."""
    if "pelvis" in skel.joints:
        return float(skel.joints["pelvis"].x)
    hips = [skel.joints[k].x for k in ("hip_l", "hip_r") if k in skel.joints]
    if hips:
        return sum(hips) / len(hips)
    xs = [j.x for j in skel.joints.values()]
    return (sum(xs) / len(xs)) if xs else float(skel.image_width) * 0.5


def reconstruct_scene(
    skeletons: Sequence[Skeleton],
    *,
    model: Optional[str] = None,
    template: Optional[dict] = None,
    focal_factor: float = 1.2,
    ground_y: float = 0.0,
    min_separation_m: float = 0.45,
    iterations: int = 10,
) -> dict:
    """Reconstruct a shared metric 3D scene from multiple skeletons in one frame."""
    valid = [s for s in skeletons if s.joints]
    if not valid:
        return {
            "schema": "slice.scene3d/1.0",
            "state": PREDICTED,
            "basis": "no skeletons with joints provided",
            "person_count": 0,
            "ground_y_m": round(float(ground_y), 4),
            "focal_px": 0.0,
            "people": [],
            "pairwise_distances_m": [],
        }

    frame_w = max(int(s.image_width) for s in valid) or 640
    frame_h = max(int(s.image_height) for s in valid) or 480
    focal_px = float(focal_factor) * float(max(frame_w, frame_h))

    raw_people: List[dict] = []
    cam_zs: List[float] = []

    for idx, skel in enumerate(valid):
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(
            skel,
            depth_result=d_res,
            template=template,
            model=model,
            iterations=iterations,
        )
        px_per_m = max(1.0, float(d_res.get("px_per_m") or 100.0))
        z_cam = focal_px / px_per_m
        u_px = _pelvis_u_px(skel)
        x_w = (u_px - 0.5 * frame_w) * (z_cam / max(1.0, focal_px))

        # Compute local posed mesh bounds for ground-plane contact alignment.
        rest_mesh = mesh.build_mesh(fit_res["betas"], template=template)
        fk = _fk_for(fit_res, template)
        posed = mesh.skin_mesh(rest_mesh, fk)
        ys = [v[1] for v in posed["vertices"]]
        xs = [v[0] for v in posed["vertices"]]
        zs = [v[2] for v in posed["vertices"]]
        min_y = min(ys) if ys else 0.0
        dy = float(ground_y) - min_y

        cam_zs.append(z_cam)
        raw_people.append({
            "index": idx,
            "name": f"Person_{idx + 1:02d}",
            "u_px": u_px,
            "z_cam": z_cam,
            "x_w": x_w,
            "y_offset": dy,
            "depth": d_res,
            "smpl_fit": fit_res,
            "local_bounds": (
                [min(xs), min(ys), min(zs)],
                [max(xs), max(ys), max(zs)],
            ),
            "collision_adjusted": False,
        })

    mean_z_cam = sum(cam_zs) / len(cam_zs)
    for p in raw_people:
        # Closer person (smaller z_cam) has larger +Z in right-handed glTF Y-up.
        p["z_w"] = mean_z_cam - p["z_cam"]

    # Non-overlap XZ guard: gently push apart pairs closer than min_separation_m.
    if min_separation_m > 0.0 and len(raw_people) > 1:
        for _ in range(4):
            moved = False
            for i in range(len(raw_people)):
                for j in range(i + 1, len(raw_people)):
                    dx = raw_people[j]["x_w"] - raw_people[i]["x_w"]
                    dz = raw_people[j]["z_w"] - raw_people[i]["z_w"]
                    dist = math.hypot(dx, dz)
                    if dist < min_separation_m:
                        push = 0.5 * (min_separation_m - dist) + 1e-4
                        if dist < 1e-6:
                            ux, uz = 1.0, 0.0
                        else:
                            ux, uz = dx / dist, dz / dist
                        raw_people[i]["x_w"] -= ux * push
                        raw_people[i]["z_w"] -= uz * push
                        raw_people[j]["x_w"] += ux * push
                        raw_people[j]["z_w"] += uz * push
                        raw_people[i]["collision_adjusted"] = True
                        raw_people[j]["collision_adjusted"] = True
                        moved = True
            if not moved:
                break

    people_out: List[dict] = []
    for p in raw_people:
        off = [round(p["x_w"], 5), round(p["y_offset"], 5), round(p["z_w"], 5)]
        bmin, bmax = p["local_bounds"]
        world_bmin = [round(bmin[k] + off[k], 5) for k in range(3)]
        world_bmax = [round(bmax[k] + off[k], 5) for k in range(3)]

        # Store a shifted copy of smpl_fit with world_offset baked into transl.
        base_t = p["smpl_fit"]["transl"]
        shifted_fit = dict(p["smpl_fit"])
        shifted_fit["transl"] = [
            round(float(base_t[0]) + off[0], 6),
            round(float(base_t[1]) + off[1], 6),
            round(float(base_t[2]) + off[2], 6),
        ]
        people_out.append({
            "index": p["index"],
            "name": p["name"],
            "state": PREDICTED,
            "world_offset_m": off,
            "camera_distance_m": round(p["z_cam"], 4),
            "collision_adjusted": p["collision_adjusted"],
            "bounds_m": {"min": world_bmin, "max": world_bmax},
            "depth": p["depth"],
            "smpl_fit": shifted_fit,
        })

    pairwise: List[dict] = []
    for i in range(len(people_out)):
        for j in range(i + 1, len(people_out)):
            a = people_out[i]["world_offset_m"]
            b = people_out[j]["world_offset_m"]
            d = math.sqrt(
                (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
            )
            pairwise.append({
                "a": people_out[i]["name"],
                "b": people_out[j]["name"],
                "distance_m": round(d, 4),
            })

    return {
        "schema": "slice.scene3d/1.0",
        "state": PREDICTED,
        "basis": (
            f"monocular pinhole depth-from-scale (focal_px={round(focal_px, 1)}), "
            f"ground_y={round(float(ground_y), 3)}m contact, "
            f"min_separation={round(float(min_separation_m), 3)}m"
        ),
        "person_count": len(people_out),
        "ground_y_m": round(float(ground_y), 4),
        "focal_px": round(focal_px, 2),
        "people": people_out,
        "pairwise_distances_m": pairwise,
    }


def _decode_embedded_buffer(doc: dict) -> bytes:
    bufs = doc.get("buffers") or []
    if not bufs:
        return b""
    uri = bufs[0].get("uri", "")
    prefix = "data:application/octet-stream;base64,"
    if not uri.startswith(prefix):
        raise ValueError("expected embedded base64 buffer URI in skinned glTF")
    return base64.b64decode(uri[len(prefix):])


def _static_softbody_kwargs(
    fit_res: dict,
    *,
    enabled: bool,
    template: Optional[dict] = None,
    settle_seconds: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> Tuple[dict, Optional[dict]]:
    if not enabled:
        return {}, None
    result = softbody.simulate_mesh(
        fit_res, template=template, neural_model=neural_model,
        settle_seconds=settle_seconds,
    )
    return {
        "extra_morph_targets": [{
            "name": "NeuralSurrogateSoftBody",
            "deltas": result["rest_deltas"],
            "weight": 1.0,
        }],
        "softbody_report": softbody.compact_report(result),
    }, result


def _validate_scene_people(scene: dict, label: str) -> List[dict]:
    if not isinstance(scene, dict):
        raise ValueError(f"{label} must be a dict as produced by reconstruct_scene")
    people = scene.get("people")
    if not isinstance(people, (list, tuple)) or not people:
        raise ValueError(f"{label} contains no people to export")
    for i, person in enumerate(people):
        if not isinstance(person, dict):
            raise ValueError(f"{label}['people'][{i}] must be a person dict")
        if "name" not in person:
            raise ValueError(f"{label}['people'][{i}] is missing required key 'name'")
        if not isinstance(person["name"], str):
            raise ValueError(f"{label}['people'][{i}]['name'] must be a string")
    return list(people)


def validate_scene_dict(scene: dict) -> None:
    """Check a caller-supplied scene dict against the invariants
    `reconstruct_scene` guarantees, raising ValueError on any violation.

    A scene dict handed straight to the scene exporters bypasses
    `reconstruct_scene`, and the consumers themselves do not defend
    against a malformed dict — mostly they fail *silently* on one: a
    NaN `world_offset_m` is copied into the glTF node extras and lands
    in the JSON as a bare `NaN` token, and a NaN fit propagates
    through skinning into the mesh (and into OBJ text as `nan`), while
    a missing key escapes as a bare KeyError and a non-dict scene as
    an AttributeError. Each person is checked for the fields the
    exporters read: `name`, the `smpl_fit` (via
    `smpl.validate_fit_dict`), `world_offset_m`, and
    `camera_distance_m`. Nothing is repaired and the dict is not
    mutated.
    """
    people = _validate_scene_people(scene, "scene")
    for i, person in enumerate(people):
        label = f"scene['people'][{i}]"
        if "smpl_fit" not in person:
            raise ValueError(f"{label} is missing required key 'smpl_fit'")
        smpl.validate_fit_dict(person["smpl_fit"], f"{label}['smpl_fit']")
        if "world_offset_m" not in person:
            raise ValueError(f"{label} is missing required key 'world_offset_m'")
        smpl._validate_transl(
            person["world_offset_m"], f"{label}['world_offset_m']"
        )
        if "camera_distance_m" not in person:
            raise ValueError(
                f"{label} is missing required key 'camera_distance_m'"
            )
        if not smpl._is_float32_number(person["camera_distance_m"]):
            raise ValueError(
                f"{label}['camera_distance_m'] must be a finite number "
                "within the float32 range"
            )


def validate_animated_scene_dict(scene: dict) -> None:
    """Check a caller-supplied animated scene dict against the
    invariants `reconstruct_animated_scene` guarantees, raising
    ValueError on any violation.

    The animated counterpart of `validate_scene_dict`: each person is
    checked for the fields `to_animated_scene_gltf` reads — `name`
    and the person's `clip`, which is checked with
    `anim3d.validate_clip_dict`, so a malformed clip fails here with
    the clip's reason instead of escaping as a bare KeyError (or, for
    NaN frame values, being packed into the merged glTF binary as
    NaN floats).
    """
    people = _validate_scene_people(scene, "animated scene")
    for i, person in enumerate(people):
        label = f"animated scene['people'][{i}]"
        if "clip" not in person:
            raise ValueError(f"{label} is missing required key 'clip'")
        anim3d.validate_clip_dict(person["clip"])


def to_scene_gltf(
    scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceScene3D",
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> dict:
    """Combine all people in a reconstructed 3D scene into one skinned glTF 2.0 dict.

    `scene` is a scene dict as produced by `reconstruct_scene`,
    checked with `validate_scene_dict`.
    """
    validate_scene_dict(scene)
    people = scene.get("people") or []
    if not people:
        raise ValueError("scene contains no people to export")

    merged_bin = bytearray()
    merged_views: List[dict] = []
    merged_accessors: List[dict] = []
    merged_nodes: List[dict] = []
    merged_materials: List[dict] = []
    merged_meshes: List[dict] = []
    merged_skins: List[dict] = []
    root_nodes: List[int] = []
    softbody_reports: List[dict] = []

    for idx, person in enumerate(people):
        p_name = person["name"]
        sb_kwargs, sb_result = _static_softbody_kwargs(
            person["smpl_fit"],
            enabled=include_softbody,
            template=template,
            settle_seconds=softbody_settle,
            neural_model=neural_model,
        )
        if sb_result is not None:
            report = softbody.compact_report(sb_result)
            report["person"] = p_name
            softbody_reports.append(report)
        sub = mesh.to_skinned_gltf(
            person["smpl_fit"],
            template=template,
            name=p_name,
            **sb_kwargs,
        )
        sub_bin = _decode_embedded_buffer(sub)

        # Align merged buffer to 4 bytes before appending each person's blob.
        while len(merged_bin) % 4:
            merged_bin.append(0)
        bin_base = len(merged_bin)
        merged_bin.extend(sub_bin)

        view_base = len(merged_views)
        acc_base = len(merged_accessors)
        node_base = len(merged_nodes)
        mat_idx = len(merged_materials)
        mesh_idx = len(merged_meshes)
        skin_idx = len(merged_skins)

        for v in sub["bufferViews"]:
            nv = dict(v)
            nv["buffer"] = 0
            nv["byteOffset"] = int(v.get("byteOffset", 0)) + bin_base
            merged_views.append(nv)

        for a in sub["accessors"]:
            na = dict(a)
            na["bufferView"] = int(a["bufferView"]) + view_base
            merged_accessors.append(na)

        for n in sub["nodes"]:
            nn = dict(n)
            if "children" in nn:
                nn["children"] = [c + node_base for c in nn["children"]]
            if "mesh" in nn:
                nn["mesh"] = mesh_idx
            if "skin" in nn:
                nn["skin"] = skin_idx
            elif "name" in nn:
                nn["name"] = f"{p_name}_{nn['name']}"
            merged_nodes.append(nn)

        # Wrap each person's skeleton + mesh under a dedicated group node so
        # Blender/Unity glTF importers create one Armature per person.
        person_root_idx = len(merged_nodes)
        merged_nodes.append({
            "name": f"{p_name}_Root",
            "children": [int(rn) + node_base for rn in sub["scenes"][0]["nodes"]],
            "extras": {
                "state": PREDICTED,
                "world_offset_m": person["world_offset_m"],
                "camera_distance_m": person["camera_distance_m"],
            },
        })
        root_nodes.append(person_root_idx)

        color = list(_PERSON_PALETTE[idx % len(_PERSON_PALETTE)])
        merged_materials.append({
            "name": f"{p_name}Material",
            "pbrMetallicRoughness": {
                "baseColorFactor": color,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.72,
            },
        })

        for m in sub["meshes"]:
            nm = {"name": m["name"], "primitives": []}
            for prim in m["primitives"]:
                np = {
                    "attributes": {
                        k: int(v) + acc_base
                        for k, v in prim["attributes"].items()
                    },
                    "indices": int(prim["indices"]) + acc_base,
                    "material": mat_idx,
                }
                if "targets" in prim:
                    np["targets"] = [
                        {k: int(v) + acc_base for k, v in target.items()}
                        for target in prim["targets"]
                    ]
                nm["primitives"].append(np)
            if "weights" in m:
                nm["weights"] = list(m["weights"])
            if "extras" in m:
                nm["extras"] = dict(m["extras"])
            merged_meshes.append(nm)

        for s in sub["skins"]:
            ns = {
                "name": f"{p_name}_SMPL24Skin",
                "skeleton": int(s["skeleton"]) + node_base,
                "joints": [int(j) + node_base for j in s["joints"]],
                "inverseBindMatrices": int(s["inverseBindMatrices"]) + acc_base,
            }
            merged_skins.append(ns)

    uri = "data:application/octet-stream;base64," + base64.b64encode(
        bytes(merged_bin)
    ).decode("ascii")

    return {
        "asset": {
            "version": "2.0",
            "generator": "slice",
            "extras": {
                "schema": "slice.scene3d/1.0",
                "state": PREDICTED,
                "person_count": len(people),
                "basis": scene.get("basis", ""),
                **({"neural_surrogate_softbody": softbody_reports} if softbody_reports else {}),
            },
        },
        "scene": 0,
        "scenes": [{"name": name, "nodes": root_nodes}],
        "nodes": merged_nodes,
        "materials": merged_materials,
        "meshes": merged_meshes,
        "skins": merged_skins,
        "buffers": [{"byteLength": len(merged_bin), "uri": uri}],
        "bufferViews": merged_views,
        "accessors": merged_accessors,
    }


def export_scene_gltf(
    scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceScene3D",
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> str:
    """Serialize a multi-person 3D scene as a self-contained glTF 2.0 JSON string."""
    doc = to_scene_gltf(
        scene, template=template, name=name,
        include_softbody=include_softbody, softbody_settle=softbody_settle,
        neural_model=neural_model,
    )
    return json.dumps(doc, indent=2)


def export_scene_glb(
    scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceScene3D",
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> bytes:
    """Serialize a multi-person 3D scene as a binary GLB 2.0 container."""
    doc = to_scene_gltf(
        scene, template=template, name=name,
        include_softbody=include_softbody, softbody_settle=softbody_settle,
        neural_model=neural_model,
    )
    return mesh.pack_glb(doc)


def export_scene_obj(
    scene: dict,
    *,
    template: Optional[dict] = None,
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> str:
    """Serialize all people in a 3D scene as a multi-object Wavefront OBJ.

    `scene` is a scene dict as produced by `reconstruct_scene`,
    checked with `validate_scene_dict`.
    """
    validate_scene_dict(scene)
    people = scene.get("people") or []
    if not people:
        raise ValueError("scene contains no people to export")

    lines = [
        "# Slice multi-person 3D scene (Wavefront OBJ)",
        f"# schema: {scene.get('schema', 'slice.scene3d/1.0')}",
        f"# state: {PREDICTED}",
        f"# person_count: {len(people)}",
        f"# basis: {scene.get('basis', '')}",
    ]
    v_offset = 0
    for person in people:
        fit_res = person["smpl_fit"]
        rest_mesh = mesh.build_mesh(fit_res["betas"], template=template)
        fk = _fk_for(fit_res, template)
        posed = mesh.skin_mesh(rest_mesh, fk)
        if include_softbody:
            _, sb_result = _static_softbody_kwargs(
                fit_res, enabled=True, template=template,
                settle_seconds=softbody_settle,
                neural_model=neural_model,
            )
            posed = dict(posed)
            posed["vertices"] = [tuple(map(float, v)) for v in sb_result["vertices"]]
            posed["normals"] = mesh._compute_normals(posed["vertices"], posed["faces"])
        lines.append(f"o {person['name']}")
        for v in posed["vertices"]:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for n in posed["normals"]:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for a, b, c in posed["faces"]:
            ia = a + 1 + v_offset
            ib = b + 1 + v_offset
            ic = c + 1 + v_offset
            lines.append(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}")
        v_offset += len(posed["vertices"])
    return "\n".join(lines) + "\n"


def _track_people_across_frames(
    frame_skeletons: Sequence[Sequence[Skeleton]],
) -> List[List[Skeleton]]:
    """Assign frame-by-frame multi-person skeletons into consistent person tracks."""
    non_empty = [
        [s for s in fr if s.joints]
        for fr in frame_skeletons
    ]
    first_idx = next((i for i, fr in enumerate(non_empty) if fr), None)
    if first_idx is None:
        return []

    # Seed tracks from the first non-empty frame ordered left-to-right.
    seed = sorted(non_empty[first_idx], key=_pelvis_u_px)
    n_frames = len(non_empty)
    tracks: List[List[Optional[Skeleton]]] = [[None] * n_frames for _ in seed]
    last_u: List[float] = []
    for t_idx, skel in enumerate(seed):
        tracks[t_idx][first_idx] = skel
        last_u.append(_pelvis_u_px(skel))

    for f_idx in range(first_idx + 1, n_frames):
        cands = list(non_empty[f_idx])
        if not cands:
            continue
        used_cands = set()
        # Greedy minimum horizontal distance assignment.
        pairs = []
        for t_idx, lu in enumerate(last_u):
            for c_idx, skel in enumerate(cands):
                pairs.append((abs(_pelvis_u_px(skel) - lu), t_idx, c_idx))
        pairs.sort(key=lambda item: item[0])
        matched_tracks = set()
        for _, t_idx, c_idx in pairs:
            if t_idx in matched_tracks or c_idx in used_cands:
                continue
            tracks[t_idx][f_idx] = cands[c_idx]
            last_u[t_idx] = _pelvis_u_px(cands[c_idx])
            matched_tracks.add(t_idx)
            used_cands.add(c_idx)

    # Backfill / forward-fill any missed frame so every track has n_frames skeletons.
    filled: List[List[Skeleton]] = []
    for tr in tracks:
        first_valid = next(s for s in tr if s is not None)
        cur = first_valid
        seq: List[Skeleton] = []
        for s in tr:
            if s is not None:
                cur = s
            seq.append(cur)
        filled.append(seq)
    return filled


def reconstruct_animated_scene(
    frame_skeletons: Sequence[Sequence[Skeleton]],
    *,
    fps: float = 24.0,
    smooth_window: int = 3,
    model: Optional[str] = None,
    template: Optional[dict] = None,
    focal_factor: float = 1.2,
    ground_y: float = 0.0,
    min_separation_m: float = 0.45,
    lock_feet: bool = True,
    iterations: int = 10,
) -> dict:
    """Track multiple people across frames and reconstruct a shared animated 3D scene."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    tracks = _track_people_across_frames(frame_skeletons)
    n_frames = len(frame_skeletons)
    if not tracks:
        return {
            "schema": "slice.scene3d.anim/1.0",
            "state": PREDICTED,
            "basis": "no skeletons with joints provided",
            "fps": float(fps),
            "n_frames": n_frames,
            "duration_s": 0.0,
            "person_count": 0,
            "ground_y_m": round(float(ground_y), 4),
            "people": [],
            "pairwise_distances_m": [],
        }

    all_skels = [s for tr in tracks for s in tr]
    frame_w = max(int(s.image_width) for s in all_skels) or 640
    frame_h = max(int(s.image_height) for s in all_skels) or 480
    focal_px = float(focal_factor) * float(max(frame_w, frame_h))

    raw_people: List[dict] = []
    cam_zs: List[float] = []
    for idx, tr_skels in enumerate(tracks):
        clip = anim3d.fit_sequence(
            tr_skels,
            fps=fps,
            smooth_window=smooth_window,
            template=template,
            model=model,
            iterations=iterations,
            lock_feet=lock_feet,
            ground_y=ground_y,
        )
        d_first = depth.estimate(tr_skels[0], model=model)
        px_per_m = max(1.0, float(d_first.get("px_per_m") or 100.0))
        z_cam = focal_px / px_per_m
        u_vals = sorted(_pelvis_u_px(s) for s in tr_skels)
        u_med = u_vals[len(u_vals) // 2]
        x_w = (u_med - 0.5 * frame_w) * (z_cam / max(1.0, focal_px))
        cam_zs.append(z_cam)
        raw_people.append({
            "index": idx,
            "name": f"Person_{idx + 1:02d}",
            "x_w": x_w,
            "z_cam": z_cam,
            "clip": clip,
            "collision_adjusted": False,
        })

    mean_z_cam = sum(cam_zs) / len(cam_zs)
    for p in raw_people:
        p["z_w"] = mean_z_cam - p["z_cam"]

    if min_separation_m > 0.0 and len(raw_people) > 1:
        for _ in range(4):
            moved = False
            for i in range(len(raw_people)):
                for j in range(i + 1, len(raw_people)):
                    dx = raw_people[j]["x_w"] - raw_people[i]["x_w"]
                    dz = raw_people[j]["z_w"] - raw_people[i]["z_w"]
                    dist = math.hypot(dx, dz)
                    if dist < min_separation_m:
                        push = 0.5 * (min_separation_m - dist) + 1e-4
                        ux, uz = (1.0, 0.0) if dist < 1e-6 else (dx / dist, dz / dist)
                        raw_people[i]["x_w"] -= ux * push
                        raw_people[i]["z_w"] -= uz * push
                        raw_people[j]["x_w"] += ux * push
                        raw_people[j]["z_w"] += uz * push
                        raw_people[i]["collision_adjusted"] = True
                        raw_people[j]["collision_adjusted"] = True
                        moved = True
            if not moved:
                break

    people_out: List[dict] = []
    for p in raw_people:
        off = [round(p["x_w"], 5), 0.0, round(p["z_w"], 5)]
        clip = dict(p["clip"])
        shifted_frames = []
        for fr in clip["frames"]:
            nfr = dict(fr)
            tr = fr["transl"]
            nfr["transl"] = [
                round(float(tr[0]) + off[0], 5),
                round(float(tr[1]) + off[1], 5),
                round(float(tr[2]) + off[2], 5),
            ]
            shifted_frames.append(nfr)
        clip["frames"] = shifted_frames
        ff = dict(clip["first_fit"])
        ff["transl"] = list(shifted_frames[0]["transl"])
        clip["first_fit"] = ff
        people_out.append({
            "index": p["index"],
            "name": p["name"],
            "state": PREDICTED,
            "world_offset_m": off,
            "camera_distance_m": round(p["z_cam"], 4),
            "collision_adjusted": p["collision_adjusted"],
            "foot_lock": clip.get("foot_lock"),
            "clip": clip,
        })

    pairwise: List[dict] = []
    for i in range(len(people_out)):
        for j in range(i + 1, len(people_out)):
            a = people_out[i]["world_offset_m"]
            b = people_out[j]["world_offset_m"]
            d = math.hypot(a[0] - b[0], a[2] - b[2])
            pairwise.append({
                "a": people_out[i]["name"],
                "b": people_out[j]["name"],
                "distance_m": round(d, 4),
            })

    return {
        "schema": "slice.scene3d.anim/1.0",
        "state": PREDICTED,
        "basis": (
            f"multi-person 2D->3D track assignment + pinhole depth-from-scale "
            f"(focal_px={round(focal_px, 1)}), ground_y={round(float(ground_y), 3)}m, "
            f"lock_feet={bool(lock_feet)}"
        ),
        "fps": float(fps),
        "n_frames": n_frames,
        "duration_s": round((n_frames - 1) / float(fps), 6) if n_frames > 1 else 0.0,
        "person_count": len(people_out),
        "ground_y_m": round(float(ground_y), 4),
        "people": people_out,
        "pairwise_distances_m": pairwise,
    }


def to_animated_scene_gltf(
    anim_scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedScene3D",
    clip_name: str = "SliceSceneMotion",
    include_softbody: bool = False,
    softbody_substeps: int = 4,
    softbody_basis: int = 12,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> dict:
    """Combine all tracked animated people into one multi-armature animated glTF 2.0 dict.

    `anim_scene` is an animated scene dict as produced by
    `reconstruct_animated_scene`, checked with
    `validate_animated_scene_dict`.
    """
    validate_animated_scene_dict(anim_scene)
    people = anim_scene.get("people") or []
    if not people:
        raise ValueError("animated scene contains no people to export")

    merged_bin = bytearray()
    merged_views: List[dict] = []
    merged_accessors: List[dict] = []
    merged_nodes: List[dict] = []
    merged_materials: List[dict] = []
    merged_meshes: List[dict] = []
    merged_skins: List[dict] = []
    merged_samplers: List[dict] = []
    merged_channels: List[dict] = []
    root_nodes: List[int] = []
    softbody_reports: List[dict] = []

    for idx, person in enumerate(people):
        p_name = person["name"]
        sb_clip = (
            softbody.simulate_clip(
                person["clip"], template=template,
                neural_model=neural_model,
                substeps_per_frame=softbody_substeps,
            )
            if include_softbody else None
        )
        if sb_clip is not None:
            report = softbody.compact_report(sb_clip)
            report["person"] = p_name
            softbody_reports.append(report)
        sub = anim3d.to_animated_gltf(
            person["clip"],
            template=template,
            name=p_name,
            clip_name=f"{p_name}_Motion",
            softbody_result=sb_clip,
            softbody_basis=softbody_basis,
        )
        sub_bin = _decode_embedded_buffer(sub)

        while len(merged_bin) % 4:
            merged_bin.append(0)
        bin_base = len(merged_bin)
        merged_bin.extend(sub_bin)

        view_base = len(merged_views)
        acc_base = len(merged_accessors)
        node_base = len(merged_nodes)
        mat_idx = len(merged_materials)
        mesh_idx = len(merged_meshes)
        skin_idx = len(merged_skins)
        sampler_base = len(merged_samplers)

        for v in sub["bufferViews"]:
            nv = dict(v)
            nv["buffer"] = 0
            nv["byteOffset"] = int(v.get("byteOffset", 0)) + bin_base
            merged_views.append(nv)

        for acc in sub["accessors"]:
            na = dict(acc)
            na["bufferView"] = int(acc["bufferView"]) + view_base
            merged_accessors.append(na)

        color = list(_PERSON_PALETTE[idx % len(_PERSON_PALETTE)])
        merged_materials.append({
            "name": f"{p_name}_Material",
            "pbrMetallicRoughness": {
                "baseColorFactor": color,
                "metallicFactor": 0.05,
                "roughnessFactor": 0.75,
            },
            "doubleSided": True,
        })

        for m in sub["meshes"]:
            nm = {"name": f"{p_name}_Mesh", "primitives": []}
            for prim in m["primitives"]:
                np = {
                    "attributes": {k: int(v) + acc_base for k, v in prim["attributes"].items()},
                    "indices": int(prim["indices"]) + acc_base,
                    "material": mat_idx,
                }
                if "targets" in prim:
                    np["targets"] = [
                        {k: int(v) + acc_base for k, v in target.items()}
                        for target in prim["targets"]
                    ]
                nm["primitives"].append(np)
            if "weights" in m:
                nm["weights"] = list(m["weights"])
            if "extras" in m:
                nm["extras"] = dict(m["extras"])
            merged_meshes.append(nm)

        for sk in sub["skins"]:
            nsk = {
                "name": f"{p_name}_Skin",
                "inverseBindMatrices": int(sk["inverseBindMatrices"]) + acc_base,
                "joints": [int(j) + node_base for j in sk["joints"]],
                "skeleton": int(sk["skeleton"]) + node_base,
            }
            merged_skins.append(nsk)

        for n in sub["nodes"]:
            nn = dict(n)
            nn["name"] = f"{p_name}_{n.get('name', 'Node')}"
            if "children" in n:
                nn["children"] = [int(c) + node_base for c in n["children"]]
            if "mesh" in n:
                nn["mesh"] = int(n["mesh"]) + mesh_idx
            if "skin" in n:
                nn["skin"] = int(n["skin"]) + skin_idx
            merged_nodes.append(nn)

        sub_roots = [int(r) + node_base for r in sub["scenes"][0]["nodes"]]
        wrapper_idx = len(merged_nodes)
        merged_nodes.append({"name": f"{p_name}_Root", "children": sub_roots})
        root_nodes.append(wrapper_idx)

        sub_anim = sub["animations"][0]
        for s in sub_anim["samplers"]:
            merged_samplers.append({
                "input": int(s["input"]) + acc_base,
                "interpolation": s.get("interpolation", "LINEAR"),
                "output": int(s["output"]) + acc_base,
            })
        for ch in sub_anim["channels"]:
            merged_channels.append({
                "sampler": int(ch["sampler"]) + sampler_base,
                "target": {
                    "node": int(ch["target"]["node"]) + node_base,
                    "path": ch["target"]["path"],
                },
            })

    uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(merged_bin)).decode("ascii")
    return {
        "asset": {
            "version": "2.0",
            "generator": "Slice multi-person animated 3D scene exporter",
            "extras": {
                "schema": "slice.scene3d.anim/gltf",
                "state": PREDICTED,
                "person_count": len(people),
                "fps": anim_scene.get("fps", 24.0),
                "n_frames": anim_scene.get("n_frames", 0),
                "basis": anim_scene.get("basis", ""),
                **({"neural_surrogate_softbody": softbody_reports} if softbody_reports else {}),
            },
        },
        "scene": 0,
        "scenes": [{"name": name, "nodes": root_nodes}],
        "nodes": merged_nodes,
        "materials": merged_materials,
        "meshes": merged_meshes,
        "skins": merged_skins,
        "animations": [{
            "name": clip_name,
            "channels": merged_channels,
            "samplers": merged_samplers,
            "extras": {
                "state": PREDICTED,
                "person_count": len(people),
                "fps": anim_scene.get("fps", 24.0),
                "n_frames": anim_scene.get("n_frames", 0),
            },
        }],
        "buffers": [{"byteLength": len(merged_bin), "uri": uri}],
        "bufferViews": merged_views,
        "accessors": merged_accessors,
    }


def export_animated_scene_gltf(
    anim_scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedScene3D",
    clip_name: str = "SliceSceneMotion",
    include_softbody: bool = False,
    softbody_substeps: int = 4,
    softbody_basis: int = 12,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> str:
    """Serialize a multi-person animated 3D scene as glTF 2.0 JSON."""
    doc = to_animated_scene_gltf(
        anim_scene, template=template, name=name, clip_name=clip_name,
        include_softbody=include_softbody, softbody_substeps=softbody_substeps,
        softbody_basis=softbody_basis,
        neural_model=neural_model,
    )
    return json.dumps(doc, indent=2)


def export_animated_scene_glb(
    anim_scene: dict,
    *,
    template: Optional[dict] = None,
    name: str = "SliceAnimatedScene3D",
    clip_name: str = "SliceSceneMotion",
    include_softbody: bool = False,
    softbody_substeps: int = 4,
    softbody_basis: int = 12,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> bytes:
    """Serialize a multi-person animated 3D scene as binary GLB 2.0."""
    doc = to_animated_scene_gltf(
        anim_scene, template=template, name=name, clip_name=clip_name,
        include_softbody=include_softbody, softbody_substeps=softbody_substeps,
        softbody_basis=softbody_basis,
        neural_model=neural_model,
    )
    return mesh.pack_glb(doc)
