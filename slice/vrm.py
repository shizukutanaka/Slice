"""VRM 1.0 (VRMC_vrm) humanoid avatar export built on Slice's SMPL-24 skinned GLB.

Produces spec-compliant `.vrm` binary containers (glTF 2.0 GLB + `VRMC_vrm`
1.0 extension) ready for VSeeFace, Cluster, UniVRM (Unity), Blender VRM
Add-on, and `@pixiv/three-vrm`, including:

- All 22 VRM 1.0 humanoid bones mapped from SMPL-24 (`hips`, `spine`, `chest`,
  `upperChest`, `neck`, `head`, `left/rightShoulder`, `UpperArm`, `LowerArm`,
  `Hand`, `UpperLeg`, `LowerLeg`, `Foot`, `Toes`).
- Canonical T-pose rest rig (`rest_pose=True` by default, per VRM 1.0 spec),
  with fitted pose metadata preserved in `asset.extras`.
- Optional embedded photo-baked UV PNG texture (`slice.texture3d`) and 5
  SMPL-beta morph targets (`Height`, `Weight`, `ShoulderWidth`, `HipWidth`,
  `LimbLength`).
- Explicit honesty/provenance metadata (`state = "predicted"`).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from . import bitmap, depth, mesh, smpl, softbody, texture3d
from .skeleton import PREDICTED, Skeleton

# SMPL-24 joint index -> VRM 1.0 humanoid bone name
SMPL_TO_VRM1_BONES: Tuple[Tuple[int, str], ...] = (
    (0, "hips"),
    (1, "leftUpperLeg"),
    (2, "rightUpperLeg"),
    (3, "spine"),
    (4, "leftLowerLeg"),
    (5, "rightLowerLeg"),
    (6, "chest"),
    (7, "leftFoot"),
    (8, "rightFoot"),
    (9, "upperChest"),
    (10, "leftToes"),
    (11, "rightToes"),
    (12, "neck"),
    (13, "leftShoulder"),
    (14, "rightShoulder"),
    (15, "head"),
    (16, "leftUpperArm"),
    (17, "rightUpperArm"),
    (18, "leftLowerArm"),
    (19, "rightLowerArm"),
    (20, "leftHand"),
    (21, "rightHand"),
)

VRM1_REQUIRED_BONES = (
    "hips",
    "spine",
    "head",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
)


def to_vrm_gltf(
    smpl_fit: dict,
    *,
    name: str = "SliceAvatar",
    author: str = "Slice",
    texture_png: Optional[bytes] = None,
    include_morph_targets: bool = True,
    rest_pose: bool = True,
    template: Optional[dict] = None,
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> dict:
    """Build a VRM 1.0 (`VRMC_vrm`) glTF 2.0 document dict from an SMPL fit.

    The effective fit — after the `rest_pose` overwrite replaces
    `thetas` / `transl` with the rest pose — is checked with
    `smpl.validate_fit_dict`: a NaN `betas` otherwise propagated into
    the document through the skinned exporter, and a non-dict
    `smpl_fit` failed in the copy below with a bare TypeError. Keys
    the overwrite replaces are not required of the caller.
    """
    if not isinstance(smpl_fit, dict):
        raise ValueError("smpl_fit must be a dict as produced by smpl.fit")
    export_fit = dict(smpl_fit)
    if rest_pose:
        export_fit["thetas"] = [0.0] * (smpl.NUM_JOINTS * 3)
        export_fit["transl"] = [0.0, 0.0, 0.0]
    smpl.validate_fit_dict(export_fit, "smpl_fit")

    extra_morph_targets = None
    softbody_report = None
    if include_softbody:
        sb_res = softbody.simulate_mesh(
            export_fit, template=template, neural_model=neural_model,
            settle_seconds=softbody_settle,
        )
        extra_morph_targets = [{
            "name": "NeuralSurrogateSoftBody",
            "deltas": sb_res["rest_deltas"],
            "weight": 1.0,
        }]
        softbody_report = softbody.compact_report(sb_res)

    doc = mesh.to_skinned_gltf(
        export_fit,
        template=template,
        name=name,
        texture_png=texture_png,
        include_morph_targets=include_morph_targets,
        extra_morph_targets=extra_morph_targets,
        softbody_report=softbody_report,
    )

    # Locate the skinned mesh node index (immediately after the 24 SMPL joint nodes).
    mesh_node_idx = smpl.NUM_JOINTS
    for idx, node in enumerate(doc.get("nodes", [])):
        if "mesh" in node and "skin" in node:
            mesh_node_idx = idx
            break

    human_bones: Dict[str, dict] = {
        vrm_name: {"node": smpl_idx}
        for smpl_idx, vrm_name in SMPL_TO_VRM1_BONES
    }

    doc.setdefault("extensionsUsed", [])
    if "VRMC_vrm" not in doc["extensionsUsed"]:
        doc["extensionsUsed"].append("VRMC_vrm")

    doc.setdefault("extensions", {})
    doc["extensions"]["VRMC_vrm"] = {
        "specVersion": "1.0",
        "meta": {
            "name": name,
            "version": "1.0",
            "authors": [author],
            "licenseUrl": "https://vrm.dev/licenses/1.0/",
            "avatarPermission": "onlyAuthor",
            "allowExcessivelyViolentUsage": False,
            "allowExcessivelySexualUsage": False,
            "commercialUsage": "personalNonProfit",
            "allowPoliticalOrReligiousUsage": False,
            "allowAntisocialOrHateUsage": False,
            "creditNotation": "required",
            "allowRedistribution": False,
            "modification": "prohibited",
        },
        "humanoid": {
            "humanBones": human_bones,
        },
        "firstPerson": {
            "meshAnnotations": [
                {"node": mesh_node_idx, "type": "both"},
            ],
        },
        "lookAt": {
            "offsetFromHeadBone": [0.0, 0.06, 0.0],
            "type": "bone",
            "rangeMapHorizontalInner": {"inputMaxValue": 90.0, "outputScale": 10.0},
            "rangeMapHorizontalOuter": {"inputMaxValue": 90.0, "outputScale": 10.0},
            "rangeMapVerticalDown": {"inputMaxValue": 90.0, "outputScale": 10.0},
            "rangeMapVerticalUp": {"inputMaxValue": 90.0, "outputScale": 10.0},
        },
        "expressions": {
            "preset": {
                "neutral": {
                    "morphTargetBinds": [],
                    "isBinary": False,
                    "overrideBlink": "none",
                    "overrideLookAt": "none",
                    "overrideMouth": "none",
                },
            },
        },
    }

    extras = doc.setdefault("asset", {}).setdefault("extras", {})
    extras["schema"] = "slice.vrm/1.0"
    extras["state"] = PREDICTED
    extras["vrm_spec_version"] = "1.0"
    extras["rest_pose"] = bool(rest_pose)
    extras["fitted_betas"] = [round(float(b), 4) for b in smpl_fit.get("betas", [])]
    if include_softbody:
        extras["neural_surrogate_softbody"] = softbody_report
    return doc


def export_vrm_bytes(
    smpl_fit: dict,
    *,
    name: str = "SliceAvatar",
    author: str = "Slice",
    texture_png: Optional[bytes] = None,
    include_morph_targets: bool = True,
    rest_pose: bool = True,
    template: Optional[dict] = None,
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> bytes:
    """Export a binary VRM 1.0 (`.vrm` / GLB 2.0) avatar."""
    doc = to_vrm_gltf(
        smpl_fit,
        name=name,
        author=author,
        texture_png=texture_png,
        include_morph_targets=include_morph_targets,
        rest_pose=rest_pose,
        template=template,
        include_softbody=include_softbody,
        softbody_settle=softbody_settle,
        neural_model=neural_model,
    )
    return mesh.pack_glb(doc)


def export_vrm_from_image(
    bmp: bitmap.Bitmap,
    skel: Skeleton,
    smpl_fit: dict,
    *,
    depth_result: Optional[dict] = None,
    name: str = "SliceAvatar",
    author: str = "Slice",
    bake_texture: bool = True,
    texture_size: int = 256,
    include_morph_targets: bool = True,
    rest_pose: bool = True,
    template: Optional[dict] = None,
    include_softbody: bool = False,
    softbody_settle: float = 0.28,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> bytes:
    """Bake photo UV texture from `bmp` (if enabled) and export a `.vrm` 1.0 avatar."""
    tex_png = None
    if bake_texture:
        d_res = depth_result if depth_result is not None else depth.estimate(skel)
        tex = texture3d.bake_texture_from_image(
            bmp, skel, smpl_fit, depth_result=d_res, size=texture_size, template=template
        )
        tex_png = tex["png_bytes"]
    return export_vrm_bytes(
        smpl_fit,
        name=name,
        author=author,
        texture_png=tex_png,
        include_morph_targets=include_morph_targets,
        rest_pose=rest_pose,
        template=template,
        include_softbody=include_softbody,
        softbody_settle=softbody_settle,
        neural_model=neural_model,
    )
