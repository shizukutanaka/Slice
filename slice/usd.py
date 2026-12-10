"""OpenUSD (`.usda` & 64-byte-aligned `.usdz`) export with UsdSkel and PBR textures.

Produces spec-compliant OpenUSD 1.0 ASCII layers (`.usda`) and uncompressed,
64-byte-aligned `.usdz` archives (compatible with Apple AR Quick Look,
visionOS / Vision Pro, Pixar USD, Blender native USD importer, Unreal Engine,
and NVIDIA Omniverse) using pure Python standard library code.

Supported features
------------------
- `SkelRoot` + 24-joint SMPL `Skeleton` (`bindTransforms` and `restTransforms`)
- `SkelBindingAPI` 4-bone Linear Blend Skinning (`primvars:skel:jointIndices`,
  `primvars:skel:jointWeights`)
- Static (`export_usda` / `export_usdz`) and multi-frame time-sampled
  (`export_animated_usda` / `export_animated_usdz`) `SkelAnimation`
- `UsdPreviewSurface` material with optional embedded photo-baked PNG texture
  (`UsdUVTexture` + `UsdPrimvarReader_float2` reading `primvars:st`)
- Explicit `customData` provenance (`schema = "slice.usd/1.0"`,
  `state = "predicted"`) honoring Slice's honesty contract.
"""

from __future__ import annotations

import struct
import zlib
from typing import List, Optional, Sequence, Tuple

from . import anim3d, mesh, smpl
from .skeleton import PREDICTED


def _sanitize_prim(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in (name or "SliceBody"))
    if not cleaned or cleaned[0].isdigit():
        cleaned = "Slice_" + cleaned
    return cleaned


def _joint_paths() -> List[str]:
    """Return hierarchical '/'-separated UsdSkel joint paths for SMPL-24."""
    paths: List[str] = []
    for idx, jname in enumerate(smpl.SMPL_JOINTS):
        parent = smpl.SMPL_PARENTS[idx]
        if parent < 0:
            paths.append(jname)
        else:
            paths.append(f"{paths[parent]}/{jname}")
    return paths


def _fmt_f(v: float) -> str:
    s = f"{float(v):.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _fmt_vec3(v: Sequence[float]) -> str:
    return f"({_fmt_f(v[0])}, {_fmt_f(v[1])}, {_fmt_f(v[2])})"


def _fmt_vec2(v: Sequence[float]) -> str:
    return f"({_fmt_f(v[0])}, {_fmt_f(v[1])})"


def _fmt_quatf_xyzw(q: Sequence[float]) -> str:
    """Format an (x, y, z, w) quaternion as USD scalar-first quatf (w, x, y, z)."""
    return f"({_fmt_f(q[3])}, {_fmt_f(q[0])}, {_fmt_f(q[1])}, {_fmt_f(q[2])})"


def _fmt_mat4_translate(t: Sequence[float]) -> str:
    """Format a USD row-vector 4x4 translation matrix (translation in row 4)."""
    return (
        f"( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), "
        f"({_fmt_f(t[0])}, {_fmt_f(t[1])}, {_fmt_f(t[2])}, 1) )"
    )


def _build_rest_offsets(rest_joints: Sequence[smpl.Vec3]) -> List[smpl.Vec3]:
    offsets: List[smpl.Vec3] = []
    for i in range(smpl.NUM_JOINTS):
        p = smpl.SMPL_PARENTS[i]
        jx, jy, jz = rest_joints[i]
        if p >= 0:
            px, py, pz = rest_joints[p]
            offsets.append((jx - px, jy - py, jz - pz))
        else:
            offsets.append((jx, jy, jz))
    return offsets


def _build_usda_document(
    *,
    prim_name: str,
    betas: Sequence[float],
    frames_transl: Sequence[smpl.Vec3],
    frames_quats: Sequence[Sequence[Tuple[float, float, float, float]]],
    fps: float,
    animated: bool,
    basis: str,
    foot_locked: bool = False,
    texture_asset: Optional[str] = None,
    template: Optional[dict] = None,
) -> str:
    """Assemble the `.usda` document behind the four USD exporters.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`
    here at the funnel so every exporter rejects what the load
    boundary rejects, before the rest joints are computed from it.
    """
    if template:
        smpl.validate_template_dict(template)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest_joints = smpl.rest_joints(betas, j_template=j_tpl, j_shapedirs=j_sd)
    rest_offsets = _build_rest_offsets(rest_joints)
    j_paths = _joint_paths()

    body = mesh.build_mesh(betas, template=template)
    verts = body["vertices"]
    faces = body["faces"]
    normals = body["normals"]
    j_idx = body["joints_0"]
    j_wts = body["weights_0"]
    uvs = mesh.compute_uvs(verts)

    n_frames = len(frames_quats)
    end_tc = max(0, n_frames - 1)

    lines: List[str] = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{prim_name}"',
        '    doc = "Slice OpenUSD UsdSkel 3D human export (state=predicted)"',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
    ]
    if animated:
        lines.extend([
            "    startTimeCode = 0",
            f"    endTimeCode = {end_tc}",
            f"    timeCodesPerSecond = {_fmt_f(fps)}",
        ])
    lines.extend([
        "    customLayerData = {",
        '        string schema = "slice.usd/1.0"',
        f'        string state = "{PREDICTED}"',
        f'        string basis = "{basis.replace(chr(34), chr(39))}"',
        f"        int nFrames = {n_frames}",
        f"        bool footLocked = {'true' if foot_locked else 'false'}",
        "    }",
        ")",
        "",
        f'def SkelRoot "{prim_name}"',
        "{",
    ])

    # Skeleton prim
    j_tokens = ", ".join(f'"{p}"' for p in j_paths)
    bind_mats = ", ".join(_fmt_mat4_translate(p) for p in rest_joints)
    rest_mats = ", ".join(_fmt_mat4_translate(o) for o in rest_offsets)
    lines.extend([
        '    def Skeleton "Skeleton" (',
        '        prepend apiSchemas = ["SkelBindingAPI"]',
        "    )",
        "    {",
        f"        uniform token[] joints = [{j_tokens}]",
        f"        uniform matrix4d[] bindTransforms = [{bind_mats}]",
        f"        uniform matrix4d[] restTransforms = [{rest_mats}]",
        f"        rel skel:animationSource = </{prim_name}/Anim>",
        "    }",
        "",
    ])

    # SkelAnimation prim
    ones = ", ".join("(1, 1, 1)" for _ in range(smpl.NUM_JOINTS))
    lines.extend([
        '    def SkelAnimation "Anim"',
        "    {",
        f"        uniform token[] joints = [{j_tokens}]",
        f"        half3[] scales = [{ones}]",
    ])
    if animated:
        lines.append("        float3[] translations.timeSamples = {")
        for fi, tr in enumerate(frames_transl):
            t_list = [
                (rest_offsets[0][0] + tr[0], rest_offsets[0][1] + tr[1], rest_offsets[0][2] + tr[2])
            ] + list(rest_offsets[1:])
            t_str = ", ".join(_fmt_vec3(v) for v in t_list)
            lines.append(f"            {fi}: [{t_str}],")
        lines.append("        }")
        lines.append("        quatf[] rotations.timeSamples = {")
        for fi, qs in enumerate(frames_quats):
            q_str = ", ".join(_fmt_quatf_xyzw(q) for q in qs)
            lines.append(f"            {fi}: [{q_str}],")
        lines.append("        }")
    else:
        tr = frames_transl[0]
        t_list = [
            (rest_offsets[0][0] + tr[0], rest_offsets[0][1] + tr[1], rest_offsets[0][2] + tr[2])
        ] + list(rest_offsets[1:])
        t_str = ", ".join(_fmt_vec3(v) for v in t_list)
        q_str = ", ".join(_fmt_quatf_xyzw(q) for q in frames_quats[0])
        lines.append(f"        float3[] translations = [{t_str}]")
        lines.append(f"        quatf[] rotations = [{q_str}]")
    lines.extend([
        "    }",
        "",
    ])

    # Skinned Mesh prim
    pts_str = ", ".join(_fmt_vec3(v) for v in verts)
    nrm_str = ", ".join(_fmt_vec3(n) for n in normals)
    fvc_str = ", ".join("3" for _ in faces)
    fvi_str = ", ".join(f"{a}, {b}, {c}" for a, b, c in faces)
    ji_str = ", ".join(f"{a}, {b}, {c}, {d}" for a, b, c, d in j_idx)
    jw_str = ", ".join(
        f"{_fmt_f(a)}, {_fmt_f(b)}, {_fmt_f(c)}, {_fmt_f(d)}" for a, b, c, d in j_wts
    )
    # USD UV origin is bottom-left (flip V from glTF top-left)
    st_str = ", ".join(_fmt_vec2((u, 1.0 - v)) for u, v in uvs)

    lines.extend([
        '    def Mesh "Body" (',
        '        prepend apiSchemas = ["SkelBindingAPI", "MaterialBindingAPI"]',
        "    )",
        "    {",
        f"        int[] faceVertexCounts = [{fvc_str}]",
        f"        int[] faceVertexIndices = [{fvi_str}]",
        f"        point3f[] points = [{pts_str}]",
        f'        normal3f[] normals = [{nrm_str}] (',
        '            interpolation = "vertex"',
        "        )",
        f"        int[] primvars:skel:jointIndices = [{ji_str}] (",
        "            elementSize = 4",
        '            interpolation = "vertex"',
        "        )",
        f"        float[] primvars:skel:jointWeights = [{jw_str}] (",
        "            elementSize = 4",
        '            interpolation = "vertex"',
        "        )",
        f"        texCoord2f[] primvars:st = [{st_str}] (",
        '            interpolation = "vertex"',
        "        )",
        f"        rel skel:skeleton = </{prim_name}/Skeleton>",
        f"        rel material:binding = </{prim_name}/Materials/BodyMat>",
        '        uniform token subdivisionScheme = "none"',
        "    }",
        "",
    ])

    # PBR Material (UsdPreviewSurface + optional UsdUVTexture)
    lines.extend([
        '    def Scope "Materials"',
        "    {",
        '        def Material "BodyMat"',
        "        {",
        f'            token outputs:surface.connect = </{prim_name}/Materials/BodyMat/PBRShader.outputs:surface>',
        "",
        '            def Shader "PBRShader"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
    ])
    if texture_asset:
        lines.append(
            f"                color3f inputs:diffuseColor.connect = </{prim_name}/Materials/BodyMat/DiffuseTex.outputs:rgb>"
        )
    else:
        lines.append("                color3f inputs:diffuseColor = (0.76, 0.72, 0.68)")
    lines.extend([
        "                float inputs:metallic = 0.05",
        "                float inputs:roughness = 0.72",
        "                token outputs:surface",
        "            }",
    ])
    if texture_asset:
        lines.extend([
            "",
            '            def Shader "STReader"',
            "            {",
            '                uniform token info:id = "UsdPrimvarReader_float2"',
            '                token inputs:varname = "st"',
            "                float2 outputs:result",
            "            }",
            "",
            '            def Shader "DiffuseTex"',
            "            {",
            '                uniform token info:id = "UsdUVTexture"',
            f"                asset inputs:file = @{texture_asset}@",
            f"                float2 inputs:st.connect = </{prim_name}/Materials/BodyMat/STReader.outputs:result>",
            '                token inputs:wrapS = "clamp"',
            '                token inputs:wrapT = "clamp"',
            "                float3 outputs:rgb",
            "            }",
        ])
    lines.extend([
        "        }",
        "    }",
        "}",
        "",
    ])
    return "\n".join(lines)


def export_usda(
    fit: dict,
    *,
    name: str = "SliceBody",
    texture_asset: Optional[str] = None,
    template: Optional[dict] = None,
) -> str:
    """Export a posed SMPL-24 `smpl.fit()` result as OpenUSD ASCII (`.usda`).

    Missing keys fall back to the neutral fit, but values that are
    present are checked with `smpl.validate_fit_dict` (on the
    effective dict, after the fallbacks): a NaN coefficient otherwise
    landed in the document text as `nan`, a string `betas` was
    silently reinterpreted digit by digit, and a short `thetas`
    escaped as a bare IndexError.
    """
    prim_name = _sanitize_prim(name)
    if not isinstance(fit, dict):
        raise ValueError("fit must be a dict as produced by smpl.fit")
    betas = fit.get("betas") or [0.0] * smpl.NUM_BETAS
    thetas = fit.get("thetas") or [0.0] * (smpl.NUM_JOINTS * 3)
    transl_in = fit.get("transl") or (0.0, 0.0, 0.0)
    smpl.validate_fit_dict(
        {"betas": betas, "thetas": thetas, "transl": transl_in}, "fit"
    )
    transl = tuple(float(v) for v in transl_in)
    quats = [
        smpl.rotmat_to_quat(smpl.rodrigues(thetas[i * 3:(i + 1) * 3]))
        for i in range(smpl.NUM_JOINTS)
    ]
    return _build_usda_document(
        prim_name=prim_name,
        betas=betas,
        frames_transl=[transl],
        frames_quats=[quats],
        fps=24.0,
        animated=False,
        basis=str(fit.get("basis", "SMPL-24 monocular 3D fit")),
        texture_asset=texture_asset,
        template=template,
    )


def export_animated_usda(
    clip: dict,
    *,
    name: str = "SliceMotion",
    texture_asset: Optional[str] = None,
    template: Optional[dict] = None,
) -> str:
    """Export a multi-frame `anim3d.fit_sequence()` clip as animated `.usda`.

    `clip` is checked with `anim3d.validate_clip_dict`: without the
    check, a missing `betas` was silently replaced with the zero
    shape by the `or` default below and a NaN translation was written
    into the document as a bare `nan` token.
    """
    anim3d.validate_clip_dict(clip)
    frames = clip.get("frames") or []
    if not frames:
        raise ValueError("clip must contain at least one frame")
    prim_name = _sanitize_prim(name)
    betas = clip.get("betas") or [0.0] * smpl.NUM_BETAS
    frames_transl = [tuple(float(v) for v in fr["transl"]) for fr in frames]
    frames_quats = [
        [tuple(float(c) for c in q) for q in fr["quats"]]
        for fr in frames
    ]
    return _build_usda_document(
        prim_name=prim_name,
        betas=betas,
        frames_transl=frames_transl,
        frames_quats=frames_quats,
        fps=float(clip.get("fps", 24.0)),
        animated=True,
        basis=str(clip.get("basis", "SMPL-24 monocular 3D animation")),
        foot_locked=bool((clip.get("foot_lock") or {}).get("enabled")),
        texture_asset=texture_asset,
        template=template,
    )


def pack_usdz(entries: Sequence[Tuple[str, bytes]]) -> bytes:
    """Pack `(filename, data)` pairs into a 64-byte-aligned uncompressed `.usdz` archive.

    Follows the Pixar/Apple USDZ specification:
    - Method 0 (`STORED`, no compression)
    - First entry is the root USD layer (`.usda`)
    - Every entry's data payload starts at a byte offset divisible by 64.
    """
    if not entries:
        raise ValueError("USDZ archive requires at least one entry")

    out = bytearray()
    central_records: List[bytes] = []

    for filename, data in entries:
        name_bytes = filename.encode("utf-8")
        crc = zlib.crc32(data) & 0xFFFFFFFF
        size = len(data)
        local_offset = len(out)

        # Compute extra-field length so that (local_offset + 30 + len(name) + extra_len) % 64 == 0
        header_without_extra = local_offset + 30 + len(name_bytes)
        rem = header_without_extra % 64
        extra_len = (64 - rem) % 64
        if 0 < extra_len < 4:
            # ZIP extra field header is 4 bytes (2-byte ID + 2-byte data size)
            extra_len += 64
        if extra_len > 0:
            extra = struct.pack("<HH", 0x1986, extra_len - 4) + (b"\x00" * (extra_len - 4))
        else:
            extra = b""

        local_header = struct.pack(
            "<4sHHHHHIIIHH",
            b"PK\x03\x04",  # signature
            20,             # version needed to extract
            0,              # general purpose bit flag
            0,              # compression method: STORED
            0,              # mod time
            0,              # mod date
            crc,
            size,
            size,
            len(name_bytes),
            len(extra),
        )
        out.extend(local_header)
        out.extend(name_bytes)
        out.extend(extra)
        assert len(out) % 64 == 0, f"USDZ payload offset {len(out)} not 64-byte aligned"
        out.extend(data)

        central_header = struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02",  # central dir signature
            20,             # version made by
            20,             # version needed
            0,              # flags
            0,              # compression: STORED
            0,              # mod time
            0,              # mod date
            crc,
            size,
            size,
            len(name_bytes),
            0,              # extra length in central dir
            0,              # file comment length
            0,              # disk number start
            0,              # internal attrs
            0,              # external attrs
            local_offset,
        )
        central_records.append(central_header + name_bytes)

    cd_offset = len(out)
    for rec in central_records:
        out.extend(rec)
    cd_size = len(out) - cd_offset

    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        len(entries),
        len(entries),
        cd_size,
        cd_offset,
        0,
    )
    out.extend(eocd)
    return bytes(out)


def verify_usdz_alignment(blob: bytes) -> bool:
    """Return True iff every entry in a `.usdz` archive is STORED and 64-byte aligned."""
    pos = 0
    count = 0
    while pos + 30 <= len(blob) and blob[pos:pos + 4] == b"PK\x03\x04":
        (_, _ver, _flag, comp, _mt, _md, _crc, csize, usize, nlen, elen) = struct.unpack_from(
            "<4sHHHHHIIIHH", blob, pos
        )
        if comp != 0 or csize != usize:
            return False
        data_offset = pos + 30 + nlen + elen
        if data_offset % 64 != 0:
            return False
        pos = data_offset + csize
        count += 1
    return count > 0


def export_usdz(
    fit: dict,
    *,
    name: str = "SliceBody",
    texture_png: Optional[bytes] = None,
    template: Optional[dict] = None,
) -> bytes:
    """Export a posed SMPL-24 `smpl.fit()` result as a 64-byte-aligned `.usdz` archive."""
    tex_name = "texture.png" if texture_png else None
    usda = export_usda(fit, name=name, texture_asset=tex_name, template=template)
    entries: List[Tuple[str, bytes]] = [(f"{_sanitize_prim(name)}.usda", usda.encode("utf-8"))]
    if texture_png:
        entries.append((tex_name, texture_png))
    return pack_usdz(entries)


def export_animated_usdz(
    clip: dict,
    *,
    name: str = "SliceMotion",
    texture_png: Optional[bytes] = None,
    template: Optional[dict] = None,
) -> bytes:
    """Export a multi-frame `anim3d.fit_sequence()` clip as an animated `.usdz` archive."""
    tex_name = "texture.png" if texture_png else None
    usda = export_animated_usda(clip, name=name, texture_asset=tex_name, template=template)
    entries: List[Tuple[str, bytes]] = [(f"{_sanitize_prim(name)}.usda", usda.encode("utf-8"))]
    if texture_png:
        entries.append((tex_name, texture_png))
    return pack_usdz(entries)
