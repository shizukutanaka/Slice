"""VRM Animation 1.0 (VRMC_vrm_animation) export for Slice 3D motion clips.

Produces spec-compliant `.vrma` binary containers (glTF 2.0 GLB +
`VRMC_vrm_animation` 1.0 extension) that retarget Slice's 3D pose capture onto
any VRM 1.0 humanoid avatar in `@pixiv/three-vrm-animation`, UniVRM (Unity),
Blender VRM Add-on, VSeeFace, and Cluster.

Honesty contract
----------------
All motion channels (`hips` translation and 22 humanoid bone quaternion tracks)
are inferred from monocular 2D pose sequences (`state = "predicted"`).
"""

from __future__ import annotations

import base64
import struct
from typing import Dict, List, Optional, Sequence

from . import anim3d, mesh, smpl, vrm
from .skeleton import PREDICTED


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def to_vrma_gltf(
    clip: dict,
    *,
    name: str = "SliceMotion",
    template: Optional[dict] = None,
) -> dict:
    """Build a VRM Animation 1.0 (`VRMC_vrm_animation`) glTF 2.0 document dict.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `clip` is a clip dict as produced by `anim3d.fit_sequence`,
    checked with `anim3d.validate_clip_dict`: without the check, a
    missing `betas` was silently replaced with the zero shape by the
    `or` default below and NaN frame values were packed into the
    binary buffer as NaN floats.
    """
    anim3d.validate_clip_dict(clip)
    frames: Sequence[dict] = clip.get("frames") or []
    if not frames:
        raise ValueError("clip must contain at least one frame")

    betas = clip.get("betas") or [0.0] * smpl.NUM_BETAS
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest_joints = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    # Map SMPL joint index -> VRMA node index (0..21)
    smpl_to_node: Dict[int, int] = {
        smpl_idx: node_idx
        for node_idx, (smpl_idx, _) in enumerate(vrm.SMPL_TO_VRM1_BONES)
    }

    children_map: Dict[int, List[int]] = {i: [] for i in range(len(vrm.SMPL_TO_VRM1_BONES))}
    for node_idx, (smpl_idx, _) in enumerate(vrm.SMPL_TO_VRM1_BONES):
        parent_smpl = smpl.SMPL_PARENTS[smpl_idx]
        if parent_smpl >= 0 and parent_smpl in smpl_to_node:
            children_map[smpl_to_node[parent_smpl]].append(node_idx)

    nodes: List[dict] = []
    human_bones: Dict[str, dict] = {}
    for node_idx, (smpl_idx, vrm_name) in enumerate(vrm.SMPL_TO_VRM1_BONES):
        parent_smpl = smpl.SMPL_PARENTS[smpl_idx]
        jx, jy, jz = rest_joints[smpl_idx]
        if parent_smpl >= 0:
            px, py, pz = rest_joints[parent_smpl]
            tx, ty, tz = jx - px, jy - py, jz - pz
        else:
            tx, ty, tz = jx, jy, jz
        node: dict = {
            "name": vrm_name,
            "translation": [round(tx, 6), round(ty, 6), round(tz, 6)],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_map[node_idx]:
            node["children"] = children_map[node_idx]
        nodes.append(node)
        human_bones[vrm_name] = {"node": node_idx}

    buf = bytearray()
    views: List[dict] = []
    accessors: List[dict] = []

    def add_accessor(raw: bytes, count: int, acc_type: str,
                     amin: Optional[List[float]] = None,
                     amax: Optional[List[float]] = None) -> int:
        _pad4(buf)
        offset = len(buf)
        buf.extend(raw)
        bv_idx = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        acc: dict = {
            "bufferView": bv_idx,
            "componentType": 5126,  # FLOAT
            "count": count,
            "type": acc_type,
        }
        if amin is not None and amax is not None:
            acc["min"] = amin
            acc["max"] = amax
        idx = len(accessors)
        accessors.append(acc)
        return idx

    # Timestamps (SCALAR, FLOAT32)
    times = [float(fr["time_s"]) for fr in frames]
    time_bytes = b"".join(struct.pack("<f", t) for t in times)
    acc_time = add_accessor(
        time_bytes, len(times), "SCALAR",
        amin=[round(min(times), 6)],
        amax=[round(max(times), 6)],
    )

    samplers: List[dict] = []
    channels: List[dict] = []

    # Hips translation track (rest hips + per-frame transl)
    r0x, r0y, r0z = rest_joints[0]
    hips_t_bytes = bytearray()
    for fr in frames:
        tx, ty, tz = fr["transl"]
        hips_t_bytes.extend(struct.pack("<fff", r0x + float(tx), r0y + float(ty), r0z + float(tz)))
    acc_hips_t = add_accessor(bytes(hips_t_bytes), len(frames), "VEC3")
    samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_hips_t})
    channels.append({"sampler": 0, "target": {"node": 0, "path": "translation"}})

    # Rotation tracks for all 22 VRM 1.0 humanoid bones
    for node_idx, (smpl_idx, _) in enumerate(vrm.SMPL_TO_VRM1_BONES):
        q_bytes = bytearray()
        for fr in frames:
            qx, qy, qz, qw = fr["quats"][smpl_idx]
            q_bytes.extend(struct.pack("<ffff", float(qx), float(qy), float(qz), float(qw)))
        acc_q = add_accessor(bytes(q_bytes), len(frames), "VEC4")
        s_idx = len(samplers)
        samplers.append({"input": acc_time, "interpolation": "LINEAR", "output": acc_q})
        channels.append({"sampler": s_idx, "target": {"node": node_idx, "path": "rotation"}})

    _pad4(buf)
    uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(buf)).decode("ascii")

    return {
        "asset": {
            "version": "2.0",
            "generator": "slice",
            "extras": {
                "schema": "slice.vrma/1.0",
                "state": PREDICTED,
                "vrma_spec_version": "1.0",
                "basis": clip.get("basis", "SMPL-24 monocular 3D motion"),
                "fps": float(clip.get("fps", 24.0)),
                "n_frames": len(frames),
                "duration_s": float(clip.get("duration_s", 0.0)),
                "foot_locked": bool((clip.get("foot_lock") or {}).get("enabled")),
            },
        },
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {
            "VRMC_vrm_animation": {
                "specVersion": "1.0",
                "humanoid": {
                    "humanBones": human_bones,
                },
            },
        },
        "scene": 0,
        "scenes": [{"name": name, "nodes": [0]}],
        "nodes": nodes,
        "animations": [
            {
                "name": name,
                "channels": channels,
                "samplers": samplers,
            }
        ],
        "buffers": [{"byteLength": len(buf), "uri": uri}],
        "bufferViews": views,
        "accessors": accessors,
    }


def export_vrma_bytes(
    clip: dict,
    *,
    name: str = "SliceMotion",
    template: Optional[dict] = None,
) -> bytes:
    """Export a binary VRM Animation 1.0 (`.vrma` / GLB 2.0) motion clip."""
    doc = to_vrma_gltf(clip, name=name, template=template)
    return mesh.pack_glb(doc)
