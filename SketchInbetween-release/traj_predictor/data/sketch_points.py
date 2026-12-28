# Adapted for standalone SketchInbetween inference. See NOTICE.
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        if a.shape[-1] == 4:
            a = a[..., :3]
        return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.uint8)
    return a.astype(np.uint8)


def ink_mask(img: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Identify dark strokes on a light canvas."""
    return to_gray(img) < int(threshold)


def farthest_point_sampling(
    cands: np.ndarray, k: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    m = len(cands)
    if m == 0 or k <= 0:
        return np.zeros(0, dtype=np.int64)
    k = min(k, m)
    rng = rng or np.random.default_rng(0)

    start = int(rng.integers(m))
    sel = np.empty(k, dtype=np.int64)
    sel[0] = start
    dist = np.linalg.norm(cands - cands[start], axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(dist))
        sel[i] = nxt
        dist = np.minimum(dist, np.linalg.norm(cands - cands[nxt], axis=1))
    return sel
