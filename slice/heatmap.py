"""Joint confidence heatmaps — the OpenPose-style output format.

Each joint becomes a Gaussian blob whose peak intensity is its
confidence: observed joints burn bright, predicted ones burn dim or
not at all. This is the standard representation deep pose estimators
both consume and produce (Hourglass/PAF/BlazePose), so rendering our
result in the same form makes Slice output directly comparable —
and shows *where* the engine is sure vs guessing.
"""

from __future__ import annotations

import math
from typing import Optional

from .bitmap import Bitmap
from .skeleton import PREDICTED, Skeleton


def render(skel: Skeleton, width: Optional[int] = None,
           height: Optional[int] = None, sigma: float = 5.0,
           predicted_gain: float = 0.3) -> Bitmap:
    """Grayscale heatmap; intensity ≈ confidence × gaussian(x, y)."""
    for label, dim in (("width", width), ("height", height)):
        if dim is not None and (isinstance(dim, bool)
                                or not isinstance(dim, int) or dim < 0):
            # a negative dimension is truthy, so it bypassed the
            # `or` fallback below and built a corrupt Bitmap
            raise ValueError(f"{label} must be a non-negative integer")
    if not math.isfinite(sigma) or sigma <= 0:
        # sigma=0 divided by zero inside the gaussian; NaN escaped
        # as a bare int() error
        raise ValueError("sigma must be positive and finite")
    if not math.isfinite(predicted_gain) or predicted_gain < 0:
        raise ValueError("predicted_gain must be finite and non-negative")
    w = width or skel.image_width
    h = height or skel.image_height
    out = Bitmap.new(w, h, (0, 0, 0, 255))
    for j in skel.joints.values():
        gain = 1.0 if j.state != PREDICTED else predicted_gain
        peak = j.confidence * gain
        if peak <= 0:
            continue
        r = max(1, int(sigma * 3))
        cx, cy = int(round(j.x)), int(round(j.y))
        for y in range(max(0, cy - r), min(h, cy + r + 1)):
            for x in range(max(0, cx - r), min(w, cx + r + 1)):
                g = math.exp(-((x - j.x) ** 2 + (y - j.y) ** 2)
                             / (2 * sigma * sigma))
                v = int(255 * peak * g)
                if v <= 0:
                    continue
                cur = out.get(x, y)
                if v > cur[0]:
                    out.set(x, y, (v, v, v, 255))
    return out


def max_at(bmp: Bitmap, x: int, y: int, radius: int = 2) -> int:
    """Peak heatmap value within `radius` of (x, y)."""
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        # a negative radius scanned an empty window and reported 0 —
        # "no heat here" — for any bitmap
        raise ValueError("radius must be a non-negative integer")
    best = 0
    for yy in range(y - radius, y + radius + 1):
        for xx in range(x - radius, x + radius + 1):
            if 0 <= xx < bmp.width and 0 <= yy < bmp.height:
                best = max(best, bmp.get(xx, yy)[0])
    return best
