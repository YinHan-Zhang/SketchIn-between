# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Points use pixel coordinates (x, y). Array indexing uses (y, x)."""

from __future__ import annotations

import numpy as np


def to_index(pts: np.ndarray) -> np.ndarray:
    xy = np.asarray(pts)
    yx = np.stack([xy[..., 1], xy[..., 0]], axis=-1)
    return np.rint(yx).astype(np.int64)


def to_xy(yx: np.ndarray) -> np.ndarray:
    yx = np.asarray(yx)
    return np.stack([yx[..., 1], yx[..., 0]], axis=-1)


def sample_map(label_map: np.ndarray, pts: np.ndarray, default: int = -1) -> np.ndarray:
    h, w = label_map.shape[:2]
    p = np.asarray(pts, dtype=np.float32)
    yx = to_index(p)
    y, x = yx[..., 0], yx[..., 1]
    inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    out = np.full(p.shape[0], default, dtype=label_map.dtype)
    out[inside] = label_map[y[inside], x[inside]]
    return out


def sample_map_bool(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    p = np.asarray(pts, dtype=np.float32)
    yx = to_index(p)
    y, x = yx[..., 0], yx[..., 1]
    inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    out = np.zeros(p.shape[0], dtype=bool)
    out[inside] = mask[y[inside], x[inside]]
    return out


def disk_offsets(radius: int) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return np.zeros((1, 2), dtype=np.int64)
    ys, xs = np.mgrid[-r : r + 1, -r : r + 1]
    m = (ys**2 + xs**2) <= r**2
    return np.stack([ys[m], xs[m]], axis=-1).astype(np.int64)


def neighbor_labels(label_map: np.ndarray, pts: np.ndarray, radius: int = 4) -> list[np.ndarray]:
    h, w = label_map.shape[:2]
    offs = disk_offsets(radius)
    p = np.asarray(pts, dtype=np.float32)
    yx = to_index(p)
    results: list[np.ndarray] = []
    for y0, x0 in yx:
        ys = np.clip(y0 + offs[:, 0], 0, h - 1)
        xs = np.clip(x0 + offs[:, 1], 0, w - 1)
        vals = np.unique(label_map[ys, xs])
        vals = vals[vals >= 0]
        results.append(vals)
    return results


def disk_kernel(radius: int) -> np.ndarray:
    r = int(radius)
    ys, xs = np.mgrid[-r : r + 1, -r : r + 1]
    return (ys**2 + xs**2) <= r**2


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    if radius <= 0:
        return m

    try:
        import cv2  # type: ignore

        k = disk_kernel(radius).astype(np.uint8)
        return cv2.dilate(m.astype(np.uint8), k, iterations=1).astype(bool)
    except ImportError:
        pass

    try:
        from scipy.ndimage import binary_dilation  # type: ignore

        return binary_dilation(m, structure=disk_kernel(radius))
    except ImportError:
        pass

    h, w = m.shape
    out = m.copy()
    for dy, dx in disk_offsets(radius):
        y0, y1 = max(0, dy), min(h, h + dy)
        x0, x1 = max(0, dx), min(w, w + dx)
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        out[y0:y1, x0:x1] |= m[sy0:sy1, sx0:sx1]
    return out


def mask_union(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("Empty mask list")
    out = masks[0].astype(bool).copy()
    for m in masks[1:]:
        out |= m.astype(bool)
    return out
