"""Unity Humanoid Avatar bridge, HumanDescription spec, and C# AssetPostprocessor.

Bridges Slice's SMPL-24 3D outputs (`.glb`, `.obj`, multi-frame 3D `.bvh`)
to Unity's Humanoid Avatar system (`UnityEngine.HumanDescription` and
`UnityEditor.ModelImporter`):

- Exact mapping from SMPL-24 joint names to Unity `HumanTrait.BoneName`
  (22 Humanoid bones; leaf hand tips `left_hand`/`right_hand` are left
  unmapped and documented explicitly).
- Right-handed Y-up (glTF/SMPL) to left-handed Y-up (Unity) coordinate
  conversion helpers: `(x, y, z) -> (x, y, -z)` and
  `(qx, qy, qz, qw) -> (-qx, -qy, qz, qw)`.
- Drop-in Unity Editor C# `AssetPostprocessor` (`SliceHumanoidPostprocessor.cs`)
  that auto-configures `ModelImporterAnimationType.Human` on imported Slice
  rigs and preserves the `state = "predicted"` honesty contract.

Honesty contract: Unity Editor itself requires a Unity license to execute
headlessly, so C# compilation is verified via `dotnet` against Unity API
stubs and the binary `.glb` / `.obj` assets are verified in headless Blender,
while runtime execution inside Unity Editor remains explicitly marked
`unity_editor_verified = False`.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import anim3d, depth, mesh, smpl, softbody
from .skeleton import PREDICTED, Skeleton

# SMPL-24 joint name -> Unity HumanTrait.BoneName (exact Unity API strings)
SMPL_TO_UNITY_HUMANOID: Dict[str, str] = {
    "pelvis": "Hips",
    "left_hip": "LeftUpperLeg",
    "right_hip": "RightUpperLeg",
    "spine1": "Spine",
    "left_knee": "LeftLowerLeg",
    "right_knee": "RightLowerLeg",
    "spine2": "Chest",
    "left_ankle": "LeftFoot",
    "right_ankle": "RightFoot",
    "spine3": "UpperChest",
    "left_foot": "LeftToes",
    "right_foot": "RightToes",
    "neck": "Neck",
    "left_collar": "LeftShoulder",
    "right_collar": "RightShoulder",
    "head": "Head",
    "left_shoulder": "LeftUpperArm",
    "right_shoulder": "RightUpperArm",
    "left_elbow": "LeftLowerArm",
    "right_elbow": "RightLowerArm",
    "left_wrist": "LeftHand",
    "right_wrist": "RightHand",
}

UNMAPPED_SMPL_JOINTS: Tuple[str, ...] = ("left_hand", "right_hand")


def gltf_pos_to_unity(p: Sequence[float]) -> Tuple[float, float, float]:
    """Convert right-handed Y-up position (glTF/SMPL) to Unity left-handed Y-up."""
    return (round(float(p[0]), 6), round(float(p[1]), 6), round(-float(p[2]), 6))


def gltf_quat_to_unity(q: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert right-handed Y-up quaternion (x,y,z,w) to Unity left-handed Y-up."""
    return (
        round(-float(q[0]), 6),
        round(-float(q[1]), 6),
        round(float(q[2]), 6),
        round(float(q[3]), 6),
    )


def human_description(
    smpl_fit_or_clip: dict,
    *,
    template: Optional[dict] = None,
) -> dict:
    """Build a Unity `HumanDescription`-compatible JSON specification for SMPL-24.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `smpl_fit_or_clip` is a fit dict as produced by `smpl.fit` or a
    clip dict as produced by `anim3d.fit_sequence`; the fit it carries
    (its `first_fit`, or the dict itself) is checked with
    `smpl.validate_fit_dict` — a NaN `betas` otherwise propagated
    into the skeleton bone positions without any error.
    """
    if not isinstance(smpl_fit_or_clip, dict):
        raise ValueError(
            "smpl_fit_or_clip must be a dict as produced by smpl.fit "
            "or anim3d.fit_sequence"
        )
    if "first_fit" in smpl_fit_or_clip:
        if "betas" not in smpl_fit_or_clip:
            raise ValueError("clip is missing required key 'betas'")
        smpl._validate_betas(smpl_fit_or_clip["betas"], "clip['betas']")
        smpl.validate_fit_dict(
            smpl_fit_or_clip["first_fit"], "clip['first_fit']"
        )
    else:
        smpl.validate_fit_dict(smpl_fit_or_clip)
    betas = smpl_fit_or_clip["betas"]
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)

    fit0 = smpl_fit_or_clip.get("first_fit", smpl_fit_or_clip)
    thetas = fit0["thetas"]
    transl = fit0["transl"]

    human_bones: List[dict] = []
    for smpl_name, unity_name in SMPL_TO_UNITY_HUMANOID.items():
        human_bones.append({
            "humanName": unity_name,
            "boneName": smpl_name,
            "limit": {"useDefaultValues": True},
        })

    skeleton_bones: List[dict] = []
    for i, smpl_name in enumerate(smpl.SMPL_JOINTS):
        p = smpl.SMPL_PARENTS[i]
        if p < 0:
            local_p = (rest[i][0] + transl[0], rest[i][1] + transl[1], rest[i][2] + transl[2])
        else:
            local_p = (
                rest[i][0] - rest[p][0],
                rest[i][1] - rest[p][1],
                rest[i][2] - rest[p][2],
            )
        aa = (thetas[3 * i], thetas[3 * i + 1], thetas[3 * i + 2])
        q = smpl.rotmat_to_quat(smpl.rodrigues(aa))
        skeleton_bones.append({
            "name": smpl_name,
            "parent": smpl.SMPL_JOINTS[p] if p >= 0 else None,
            "position": list(gltf_pos_to_unity(local_p)),
            "rotation": list(gltf_quat_to_unity(q)),
            "scale": [1.0, 1.0, 1.0],
        })

    return {
        "schema": "slice.unity.humanoid/1.0",
        "state": PREDICTED,
        "unity_editor_verified": False,
        "recommended_gltf_package": "com.unity.cloud.gltfast",
        "coordinate_system": "Unity left-handed Y-up metres (Z flipped from glTF/SMPL)",
        "basis": smpl_fit_or_clip.get(
            "basis",
            "SMPL-24 parametric rig mapped to Unity Humanoid Avatar bones",
        ),
        "human": human_bones,
        "skeleton": skeleton_bones,
        "unmapped_smpl_joints": list(UNMAPPED_SMPL_JOINTS),
        "upperArmTwist": 0.5,
        "lowerArmTwist": 0.5,
        "upperLegTwist": 0.5,
        "lowerLegTwist": 0.5,
        "armStretch": 0.05,
        "legStretch": 0.05,
        "feetSpacing": 0.0,
        "hasTranslationDoF": False,
    }


def generate_postprocessor_cs(namespace: str = "Slice.Editor") -> str:
    """Generate a drop-in Unity Editor C# AssetPostprocessor for Slice SMPL-24 rigs."""
    pairs = ",\n".join(
        f'            ("{smpl_name}", "{unity_name}")'
        for smpl_name, unity_name in SMPL_TO_UNITY_HUMANOID.items()
    )
    return f"""// Auto-generated by Slice (slice.unity) — SMPL-24 -> Unity Humanoid Avatar mapper.
// Honesty contract: all Slice 3D joint positions, rotations, and body meshes are
// state = "predicted" (inferred from monocular 2D poses, not 3D-scanned).
#if UNITY_EDITOR
using System;
using UnityEditor;
using UnityEngine;

namespace {namespace}
{{
    /// <summary>
    /// Automatically configures imported Slice SMPL-24 character assets as Unity
    /// Humanoid Avatars using the 22-bone SMPL-24 to HumanBodyBones mapping.
    /// Place this script under Assets/Editor/ in your Unity project.
    /// </summary>
    public sealed class SliceHumanoidPostprocessor : AssetPostprocessor
    {{
        private static readonly (string SmplBone, string UnityBone)[] BoneMap = new[]
        {{
{pairs}
        }};

        private void OnPreprocessModel()
        {{
            if (!IsSliceRigAsset(assetPath))
            {{
                return;
            }}

            var importer = assetImporter as ModelImporter;
            if (importer == null)
            {{
                return;
            }}

            importer.animationType = ModelImporterAnimationType.Human;
            importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;

            var desc = importer.humanDescription;
            var humanBones = new HumanBone[BoneMap.Length];
            for (int i = 0; i < BoneMap.Length; i++)
            {{
                humanBones[i] = new HumanBone
                {{
                    boneName = BoneMap[i].SmplBone,
                    humanName = BoneMap[i].UnityBone,
                    limit = new HumanLimit {{ useDefaultValues = true }},
                }};
            }}

            desc.human = humanBones;
            desc.upperArmTwist = 0.5f;
            desc.lowerArmTwist = 0.5f;
            desc.upperLegTwist = 0.5f;
            desc.lowerLegTwist = 0.5f;
            desc.armStretch = 0.05f;
            desc.legStretch = 0.05f;
            desc.feetSpacing = 0.0f;
            desc.hasTranslationDoF = false;
            importer.humanDescription = desc;

            Debug.Log("[Slice] Configured Humanoid Avatar (state=predicted) for: " + assetPath);
        }}

        public static bool IsSliceRigAsset(string path)
        {{
            if (string.IsNullOrEmpty(path))
            {{
                return false;
            }}
            string normalized = path.Replace('\\\\', '/').ToLowerInvariant();
            return normalized.Contains("/slice/")
                || normalized.EndsWith("_skinned.glb", StringComparison.Ordinal)
                || normalized.EndsWith("_skinned.gltf", StringComparison.Ordinal)
                || normalized.EndsWith("_skinned.fbx", StringComparison.Ordinal);
        }}
    }}
}}
#endif
"""


def _unity_readme(has_animation: bool) -> str:
    anim_line = (
        "- `figure_skinned.glb` — animated 24-bone SMPL skinned mesh with `SliceMotion` clip.\n"
        "- `figure_3d.bvh` + `figure_3d.bvh.json` — multi-frame 3D BVH motion & provenance.\n"
        if has_animation
        else "- `figure_skinned.glb` — single-frame 24-bone SMPL skinned mesh (binary glTF 2.0).\n"
    )
    return (
        "# Slice -> Unity Import Package\n\n"
        "## Contents\n"
        f"{anim_line}"
        "- `figure_skinned.obj` — posed static mesh (imports natively into Unity with no packages).\n"
        "- `slice_humanoid.json` — Unity `HumanDescription` mapping (22 SMPL-24 -> Humanoid bones, Z-flipped).\n"
        "- `Editor/SliceHumanoidPostprocessor.cs` — Unity Editor `AssetPostprocessor` auto-configuring Humanoid Avatar.\n"
        "- `neural_surrogate_softbody.json` — optional neural surrogate soft-body provenance plus morph-compression error/payload report.\n\n"
        "## Quick Import in Unity\n"
        "1. Install **glTFast** (`com.unity.cloud.gltfast`) via Unity Package Manager for `.glb` skinning/animation,\n"
        "   or drop `figure_skinned.obj` directly into `Assets/Slice/` with zero extra packages.\n"
        "2. Copy `Editor/SliceHumanoidPostprocessor.cs` into `Assets/Editor/`.\n"
        "3. Copy `figure_skinned.glb` into `Assets/Slice/` — the postprocessor maps the 24 SMPL bones to Unity Humanoid.\n\n"
        "## Honesty Contract\n"
        "All 3D depth, SMPL parameters, and mesh vertices carry `state = \"predicted\"`.\n"
        "The `.glb` / `.obj` assets and C# script are verified via headless Blender and `dotnet` compilation;\n"
        "runtime execution inside Unity Editor has not been verified on a licensed Unity instance.\n"
    )


def export_unity_package(
    skel_or_seq: Union[Skeleton, Sequence[Skeleton]],
    out_dir: str,
    *,
    fps: float = 24.0,
    name: str = "SliceSkinnedBody",
    template: Optional[dict] = None,
    model: Optional[str] = None,
    iterations: int = 10,
    include_softbody: bool = False,
    softbody_basis: int = 12,
    neural_model: Optional[softbody.NeuralConstitutiveModel] = None,
) -> dict:
    """Export a complete Unity-ready asset folder for a Skeleton or Skeleton sequence."""
    os.makedirs(out_dir, exist_ok=True)
    editor_dir = os.path.join(out_dir, "Editor")
    os.makedirs(editor_dir, exist_ok=True)

    is_seq = not isinstance(skel_or_seq, Skeleton)
    animated_compression_report = None
    if is_seq:
        seq = list(skel_or_seq)
        if not seq:
            raise ValueError("skeleton sequence must not be empty")
        clip = anim3d.fit_sequence(
            seq, fps=fps, template=template, model=model, iterations=iterations,
        )
        sb_clip = (
            softbody.simulate_clip(clip, template=template, neural_model=neural_model)
            if include_softbody else None
        )
        gltf_doc = anim3d.to_animated_gltf(
            clip, template=template, name=name, softbody_result=sb_clip,
            softbody_basis=softbody_basis,
        )
        glb_bytes = mesh.pack_glb(gltf_doc)
        if sb_clip is not None:
            animated_compression_report = (
                gltf_doc.get("asset", {}).get("extras", {})
                .get("softbody", {}).get("morph_compression")
            )
        sb_first = None
        if sb_clip is not None:
            # OBJ is a static first-frame snapshot; use the same simulated state
            # as frame zero of the animated GLB rather than a second solve.
            sb_first = dict(sb_clip)
            sb_first["vertices"] = sb_clip["frames"][0]["vertices"]
        obj_text = mesh.export_obj(
            clip["first_fit"], template=template, softbody_result=sb_first
        )
        desc = human_description(clip, template=template)
        bvh_path = os.path.join(out_dir, "figure_3d.bvh")
        with open(bvh_path, "w", encoding="utf-8") as f:
            f.write(anim3d.export_bvh_3d(clip, template=template))
        bvh_report_path = bvh_path + ".json"
        with open(bvh_report_path, "w", encoding="utf-8") as f:
            json.dump(anim3d.bvh_3d_report(clip), f, indent=2)
    else:
        d_res = depth.estimate(skel_or_seq, model=model)
        fit_res = smpl.fit(
            skel_or_seq, depth_result=d_res, template=template, model=model, iterations=iterations,
        )
        sb_res = (
            softbody.simulate_mesh(fit_res, template=template, neural_model=neural_model)
            if include_softbody else None
        )
        sb_kwargs = {}
        if sb_res is not None:
            sb_kwargs = {
                "extra_morph_targets": [{
                    "name": "NeuralSurrogateSoftBody",
                    "deltas": sb_res["rest_deltas"],
                    "weight": 1.0,
                }],
                "softbody_report": softbody.compact_report(sb_res),
            }
        glb_bytes = mesh.export_skinned_glb(
            fit_res, template=template, name=name, **sb_kwargs
        )
        obj_text = mesh.export_obj(fit_res, template=template, softbody_result=sb_res)
        desc = human_description(fit_res, template=template)
        bvh_path = None
        bvh_report_path = None

    glb_path = os.path.join(out_dir, "figure_skinned.glb")
    with open(glb_path, "wb") as f:
        f.write(glb_bytes)

    obj_path = os.path.join(out_dir, "figure_skinned.obj")
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(obj_text)

    humanoid_path = os.path.join(out_dir, "slice_humanoid.json")
    with open(humanoid_path, "w", encoding="utf-8") as f:
        json.dump(desc, f, indent=2)

    cs_path = os.path.join(editor_dir, "SliceHumanoidPostprocessor.cs")
    with open(cs_path, "w", encoding="utf-8") as f:
        f.write(generate_postprocessor_cs())

    readme_path = os.path.join(out_dir, "README_UNITY.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(_unity_readme(has_animation=is_seq))

    softbody_path = None
    if include_softbody:
        softbody_path = os.path.join(out_dir, "neural_surrogate_softbody.json")
        report = softbody.compact_report(sb_clip if is_seq else sb_res)
        if animated_compression_report is not None:
            report["morph_compression"] = animated_compression_report
        with open(softbody_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return {
        "out_dir": out_dir,
        "glb": glb_path,
        "obj": obj_path,
        "humanoid_json": humanoid_path,
        "postprocessor_cs": cs_path,
        "readme": readme_path,
        "bvh": bvh_path,
        "bvh_report": bvh_report_path,
        "softbody_report": softbody_path,
        "neural_surrogate_softbody": bool(include_softbody),
        "animated": is_seq,
        "state": PREDICTED,
        "unity_editor_verified": False,
    }
