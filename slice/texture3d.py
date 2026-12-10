"""Photo-to-3D UV texture projection and baking (pure stdlib).

Projects colors from the input 2D image onto the fitted SMPL-24 skinned mesh's
UV atlas (`slice.mesh.compute_uvs`) using barycentric triangle rasterization,
rejects background pixels, dilates UV borders to prevent mip/bilinear seams,
and encodes an embedded PNG texture for glTF 2.0 / GLB export.

Honesty contract
----------------
Front-facing surface colors are sampled from the input image, while back-facing
and occluded surfaces are projected/mirrored from the single view. The baked
texture is explicitly tagged `state = "predicted"` with `observed_texel_ratio`
reporting what fraction of covered UV texels sampled foreground image pixels.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from . import bitmap, depth, mesh, smpl
from .skeleton import PREDICTED, Skeleton

RGBA = Tuple[int, int, int, int]


def _estimate_bg_color(bmp: bitmap.Bitmap) -> Tuple[int, int, int]:
    """Median RGB of the four image corners as background reference."""
    w, h = bmp.width, bmp.height
    corners = [
        bmp.get(0, 0),
        bmp.get(max(0, w - 1), 0),
        bmp.get(0, max(0, h - 1)),
        bmp.get(max(0, w - 1), max(0, h - 1)),
    ]
    rs = sorted(c[0] for c in corners)
    gs = sorted(c[1] for c in corners)
    bs = sorted(c[2] for c in corners)
    return (rs[1], gs[1], bs[1])


def _is_background(px: RGBA, bg: Tuple[int, int, int], tol: int = 24) -> bool:
    if px[3] < 20:
        return True
    return (
        abs(px[0] - bg[0]) + abs(px[1] - bg[1]) + abs(px[2] - bg[2])
    ) <= tol


def _foreground_fallback_color(bmp: bitmap.Bitmap, bg: Tuple[int, int, int]) -> RGBA:
    """Mean color of non-background pixels (strided sample) as safe fallback."""
    sr = sg = sb = cnt = 0
    step = max(1, min(bmp.width, bmp.height) // 48)
    for y in range(0, bmp.height, step):
        for x in range(0, bmp.width, step):
            px = bmp.get(x, y)
            if not _is_background(px, bg):
                sr += px[0]
                sg += px[1]
                sb += px[2]
                cnt += 1
    if cnt == 0:
        return (180, 184, 192, 255)
    return (sr // cnt, sg // cnt, sb // cnt, 255)


def _project_params(
    bmp: bitmap.Bitmap,
    skel: Skeleton,
    posed_verts: Sequence[Tuple[float, float, float]],
    d_res: dict,
) -> Tuple[float, float, float, float, float]:
    """Return (cx_3d, cy_3d, cx_img, cy_img, px_per_m) mapping 3D -> 2D image."""
    xs = [v[0] for v in posed_verts]
    ys = [v[1] for v in posed_verts]
    cx_3d = 0.5 * (min(xs) + max(xs))
    cy_3d = 0.5 * (min(ys) + max(ys))
    span_y_3d = max(0.3, max(ys) - min(ys))

    if skel.joints:
        jxs = [j.x for j in skel.joints.values()]
        jys = [j.y for j in skel.joints.values()]
        cx_img = 0.5 * (min(jxs) + max(jxs))
        cy_img = 0.5 * (min(jys) + max(jys))
        span_y_img = max(16.0, max(jys) - min(jys))
    else:
        cx_img = 0.5 * bmp.width
        cy_img = 0.5 * bmp.height
        span_y_img = 0.7 * bmp.height

    px_per_m = float(d_res.get("px_per_m") or (span_y_img / span_y_3d))
    px_per_m = max(10.0, px_per_m)
    return cx_3d, cy_3d, cx_img, cy_img, px_per_m


def _dilate_once(
    buf: bytearray,
    filled: bytearray,
    size: int,
) -> None:
    """Fill unfilled pixels adjacent to filled pixels (prevents UV seam bleed)."""
    new_filled = bytearray(filled)
    for y in range(size):
        row = y * size
        for x in range(size):
            idx = row + x
            if filled[idx]:
                continue
            sr = sg = sb = cnt = 0
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= size:
                    continue
                nrow = ny * size
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= size:
                        continue
                    nidx = nrow + nx
                    if filled[nidx]:
                        off = nidx * 4
                        sr += buf[off]
                        sg += buf[off + 1]
                        sb += buf[off + 2]
                        cnt += 1
            if cnt:
                off = idx * 4
                buf[off] = sr // cnt
                buf[off + 1] = sg // cnt
                buf[off + 2] = sb // cnt
                buf[off + 3] = 255
                new_filled[idx] = 1
    filled[:] = new_filled


def bake_texture_from_image(
    bmp: bitmap.Bitmap,
    skel: Skeleton,
    smpl_fit: dict,
    *,
    depth_result: Optional[dict] = None,
    size: int = 256,
    template: Optional[dict] = None,
) -> dict:
    """Bake a UV-mapped PNG texture for `smpl_fit` by projecting `bmp` onto the mesh.

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`.

    `smpl_fit` itself is checked with `smpl.validate_fit_dict`: the
    direct key reads below otherwise let a missing key escape as a
    bare KeyError and a NaN coefficient surface as an unrelated
    conversion error deep in the bake.

    `depth_result` is checked with `depth.validate_depth_result`:
    only its `px_per_m` is read here, but a non-dict result escaped
    as a bare AttributeError, a string `px_per_m` as a bare float()
    error, a NaN one was silently replaced by the clamp floor, and
    an infinite one overflowed mid-bake.
    """
    if size < 32 or size > 2048:
        raise ValueError("texture size must be between 32 and 2048")
    # A caller-supplied template bypasses load_template, and the direct
    # key reads below run before mesh.build_mesh — its incidental
    # downstream check — so a missing key escaped as a bare KeyError
    # and a non-dict template as a TypeError. Check the dict here, at
    # the entry, like the other template consumers do.
    if template:
        smpl.validate_template_dict(template)
    smpl.validate_fit_dict(smpl_fit, "smpl_fit")
    if depth_result is not None:
        depth.validate_depth_result(depth_result)

    d_res = depth_result if depth_result is not None else depth.estimate(skel)
    betas = smpl_fit["betas"]
    thetas = smpl_fit["thetas"]
    transl = smpl_fit["transl"]

    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest_mesh = mesh.build_mesh(betas, template=template)
    fk = smpl.forward_kinematics(betas, thetas, transl, j_template=j_tpl, j_shapedirs=j_sd)
    posed = mesh.skin_mesh(rest_mesh, fk)

    uvs = rest_mesh.get("uvs") or mesh.compute_uvs(rest_mesh["vertices"])
    verts = posed["vertices"]
    faces = posed["faces"]

    bg = _estimate_bg_color(bmp)
    fallback = _foreground_fallback_color(bmp, bg)
    cx_3d, cy_3d, cx_img, cy_img, px_per_m = _project_params(bmp, skel, verts, d_res)

    buf = bytearray(fallback) * (size * size)
    filled = bytearray(size * size)
    zbuf = [-1e9] * (size * size)

    obs_count = 0
    cov_count = 0
    w_img, h_img = bmp.width, bmp.height
    scale = float(size - 1)

    for i0, i1, i2 in faces:
        u0, v0 = uvs[i0][0] * scale, uvs[i0][1] * scale
        u1, v1 = uvs[i1][0] * scale, uvs[i1][1] * scale
        u2, v2 = uvs[i2][0] * scale, uvs[i2][1] * scale

        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom

        min_x = max(0, int(min(u0, u1, u2)))
        max_x = min(size - 1, int(max(u0, u1, u2)) + 1)
        min_y = max(0, int(min(v0, v1, v2)))
        max_y = min(size - 1, int(max(v0, v1, v2)) + 1)

        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        for ty in range(min_y, max_y + 1):
            row = ty * size
            for tx in range(min_x, max_x + 1):
                w0 = ((v1 - v2) * (tx - u2) + (u2 - u1) * (ty - v2)) * inv_d
                if w0 < -1e-4:
                    continue
                w1 = ((v2 - v0) * (tx - u2) + (u0 - u2) * (ty - v2)) * inv_d
                if w1 < -1e-4:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-4:
                    continue

                pz = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
                idx = row + tx
                if filled[idx] and pz < zbuf[idx]:
                    continue

                px3 = w0 * p0[0] + w1 * p1[0] + w2 * p2[0]
                py3 = w0 * p0[1] + w1 * p1[1] + w2 * p2[1]
                ix = int(round(cx_img + (px3 - cx_3d) * px_per_m))
                iy = int(round(cy_img - (py3 - cy_3d) * px_per_m))

                col = fallback
                is_obs = False
                if 0 <= ix < w_img and 0 <= iy < h_img:
                    sample = bmp.get(ix, iy)
                    if not _is_background(sample, bg):
                        col = (sample[0], sample[1], sample[2], 255)
                        is_obs = True

                if not filled[idx]:
                    cov_count += 1
                    if is_obs:
                        obs_count += 1
                elif is_obs:
                    # Prefer observed foreground over fallback if front-most
                    pass

                off = idx * 4
                buf[off] = col[0]
                buf[off + 1] = col[1]
                buf[off + 2] = col[2]
                buf[off + 3] = 255
                filled[idx] = 1
                zbuf[idx] = pz

    for _ in range(3):
        _dilate_once(buf, filled, size)

    tex_bmp = bitmap.Bitmap(size, size, bytes(buf))
    png_bytes = bitmap.encode_png(tex_bmp)
    ratio = round(obs_count / max(1, cov_count), 4)
    return {
        "schema": "slice.texture3d/1.0",
        "state": PREDICTED,
        "basis": (
            "orthographic photo-to-UV projection with background rejection and "
            "3-pass border dilation; occluded/back surfaces inferred from single view"
        ),
        "width": size,
        "height": size,
        "covered_texels": cov_count,
        "observed_texel_ratio": ratio,
        "png_bytes": png_bytes,
    }


def export_textured_glb(
    bmp: bitmap.Bitmap,
    skel: Skeleton,
    smpl_fit: dict,
    *,
    depth_result: Optional[dict] = None,
    size: int = 256,
    include_morph_targets: bool = True,
    template: Optional[dict] = None,
    name: str = "SliceTexturedBody",
) -> bytes:
    """Bake photo texture onto UVs and export a textured, morph-target skinned GLB."""
    tex = bake_texture_from_image(
        bmp, skel, smpl_fit, depth_result=depth_result, size=size, template=template
    )
    return mesh.export_skinned_glb(
        smpl_fit,
        template=template,
        name=name,
        texture_png=tex["png_bytes"],
        include_morph_targets=include_morph_targets,
    )
