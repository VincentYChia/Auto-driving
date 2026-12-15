"""docs/archive/NARRATION_PLAN.md N1: object masks for the intervention test bed (numpy only).

- ``rect_of_box``: a road user's 3D box from the recordings (lidar frame: x, y, z, length, width, height, heading),
  projected into the front camera with its calibration (``sensor2lidar`` rotation and translation, intrinsics) and
  scaled to the view's image, as a pixel rectangle ``[x0, y0, x1, y1)``; None when the box is not wholly in front of
  the camera or too small.
- ``control_rect``: the same rectangle mirrored left-right on the same rows, moved sideways if it would touch any road
  user: what masking does to a plan by itself.
- ``fill_rects``: each rectangle filled from the colours on its border (the mean of a left-right and a top-bottom linear
  blend), so the object disappears into its surroundings without a hard grey patch.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

SRC_W, SRC_H = 1920, 1080  # the front camera's frames (CAM_F0)
VIEW_W = 640  # pilot_view.WIDTH: the view keeps the aspect, so the image is 640 x 360
MIN_PX = 6
NEAR_Z = 0.1


def box_corners(box: Sequence[float]) -> np.ndarray:
    """The 8 corners [8, 3] of a box (x, y, z centre, length, width, height, heading about z)."""
    x, y, z, l, w, h, yaw = (float(v) for v in box[:7])
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx in (-l / 2, l / 2):
        for dy in (-w / 2, w / 2):
            for dz in (-h / 2, h / 2):
                pts.append([x + c * dx - s * dy, y + s * dx + c * dy, z + dz])
    return np.array(pts)


def to_camera(points_lidar: np.ndarray, s2l_rot: np.ndarray, s2l_trans: np.ndarray) -> np.ndarray:
    """Lidar-frame points [n, 3] in the camera frame (``sensor2lidar`` maps camera points into the lidar frame)."""
    R, t = np.asarray(s2l_rot, dtype=float), np.asarray(s2l_trans, dtype=float)
    return (np.asarray(points_lidar, dtype=float) - t) @ R  # = R^T (p - t) for each row


def project(points_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame points [n, 3] (z forward) to pixels [n, 2] of the source image."""
    K = np.asarray(K, dtype=float)[:3, :3]
    p = points_cam @ K.T
    return p[:, :2] / p[:, 2:3]


def rect_of_box(box, s2l_rot, s2l_trans, K, view_w: int = VIEW_W, src_w: int = SRC_W, src_h: int = SRC_H,
                min_px: int = MIN_PX) -> Optional[List[int]]:
    """The box's pixel rectangle ``[x0, y0, x1, y1)`` on the view's image, clipped to it, or None."""
    cam = to_camera(box_corners(box), s2l_rot, s2l_trans)
    if (cam[:, 2] <= NEAR_Z).any():
        return None
    uv = project(cam, K) * (view_w / src_w)
    view_h = int(round(src_h * view_w / src_w))
    x0, y0 = max(0, int(math.floor(uv[:, 0].min()))), max(0, int(math.floor(uv[:, 1].min())))
    x1, y1 = min(view_w, int(math.ceil(uv[:, 0].max()))), min(view_h, int(math.ceil(uv[:, 1].max())))
    if x1 - x0 < min_px or y1 - y0 < min_px:
        return None
    return [x0, y0, x1, y1]


def overlaps(a: Sequence[int], b: Sequence[int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def control_rect(rect: Sequence[int], others: Sequence[Sequence[int]], width: int = VIEW_W) -> Optional[List[int]]:
    """The mirrored rectangle on the same rows, else the nearest free sideways shift of it; None if none is free."""
    x0, y0, x1, y1 = rect
    w = x1 - x0
    base = width - x1
    starts = [base] + [base + s * d for d in range(4, width, 4) for s in (1, -1)]  # nearest shifts first, 4 px apart
    for s in starts:
        if s < 0 or s + w > width:
            continue
        cand = [s, y0, s + w, y1]
        if not any(overlaps(cand, o) for o in others):
            return cand
    return None


def fill_gray(img: np.ndarray, rects: Sequence[Sequence[int]]) -> np.ndarray:
    """NARRATION_PLAN N7's repeatability check: a copy of ``img`` with each rectangle flat mid-grey."""
    out = np.asarray(img).copy()
    H, W = out.shape[:2]
    for x0, y0, x1, y1 in rects:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = 128
    return out


def fill_rects(img: np.ndarray, rects: Sequence[Sequence[int]]) -> np.ndarray:
    """A copy of ``img`` [H, W, 3] with each rectangle filled from its border colours."""
    out = np.asarray(img, dtype=np.float32).copy()
    H, W = out.shape[:2]
    for x0, y0, x1, y1 in rects:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        h, w = y1 - y0, x1 - x0
        parts = []
        xl = x0 - 1 if x0 > 0 else (x1 if x1 < W else None)
        xr = x1 if x1 < W else (x0 - 1 if x0 > 0 else None)
        if xl is not None:
            a = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
            parts.append(out[y0:y1, xl][:, None, :] * (1 - a) + out[y0:y1, xr][:, None, :] * a)
        yt = y0 - 1 if y0 > 0 else (y1 if y1 < H else None)
        yb = y1 if y1 < H else (y0 - 1 if y0 > 0 else None)
        if yt is not None:
            b = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            parts.append(out[yt, x0:x1][None, :, :] * (1 - b) + out[yb, x0:x1][None, :, :] * b)
        fill = sum(parts) / len(parts) if parts else out.reshape(-1, out.shape[2]).mean(0)
        out[y0:y1, x0:x1] = fill
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
