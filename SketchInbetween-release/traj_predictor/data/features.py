# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Online endpoint features for the trajectory predictor."""

import numpy as np

from ..common import IMAGE_H, IMAGE_W
from . import candidates, regions
from . import sketch_points as sp

PATCH = 24
SIGMA_HEAT = 1.5


def downsample_mask_to_grid(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    gh, gw = grid
    h, w = mask.shape
    ys = np.clip(((np.arange(gh) + 0.5) * (h / gh)).astype(int), 0, h - 1)
    xs = np.clip(((np.arange(gw) + 0.5) * (w / gw)).astype(int), 0, w - 1)
    return mask[np.ix_(ys, xs)]


def corr_map(F0: np.ndarray, FT: np.ndarray, pt: np.ndarray) -> np.ndarray:
    gh, gw, C = F0.shape
    h, w = IMAGE_H, IMAGE_W
    gy = int(np.clip(pt[1] / h * gh, 0, gh - 1))
    gx = int(np.clip(pt[0] / w * gw, 0, gw - 1))
    f = F0[gy, gx]
    fn = f / max(np.linalg.norm(f), 1e-8)
    FTn = FT / np.maximum(np.linalg.norm(FT, axis=-1, keepdims=True), 1e-8)
    return np.einsum("c,hwc->hw", fn, FTn)


def build_score_map(
    pair, tgt_regions: np.ndarray, scores: np.ndarray, grid: tuple[int, int]
) -> np.ndarray:
    gh, gw = grid
    h, w = pair.MT.shape
    ys = np.clip(((np.arange(gh) + 0.5) * (h / gh)).astype(int), 0, h - 1)
    xs = np.clip(((np.arange(gw) + 0.5) * (w / gw)).astype(int), 0, w - 1)
    lab = pair.MT[np.ix_(ys, xs)]
    out = np.zeros((gh, gw), dtype=np.float32)
    for b, s in zip(tgt_regions, scores):
        out[lab == int(b)] = max(
            out[lab == int(b)].max() if (lab == int(b)).any() else 0.0, float(s)
        )
    return out


def crop_patch(img_gray: np.ndarray, pt: np.ndarray, size: int = PATCH) -> np.ndarray:
    h, w = img_gray.shape
    x0 = int(round(pt[0])) - size // 2
    y0 = int(round(pt[1])) - size // 2
    out = np.ones((size, size), dtype=np.float32)
    for j in range(size):
        for i in range(size):
            x, y = x0 + i, y0 + j
            if 0 <= x < w and 0 <= y < h:
                out[j, i] = img_gray[y, x]
    return out


def build_sg_prior(
    pts0, ptsT, conf, query_pts, grid, sigma_px: float = 24.0, k: int = 8, radius: float = 200.0
):
    gh, gw = grid
    N = len(query_pts)
    out = np.zeros((N, gh, gw), dtype=np.float32)
    if pts0 is None or ptsT is None or len(pts0) < 2:
        return out
    from scipy.spatial import cKDTree

    pts0 = np.asarray(pts0, dtype=np.float64)
    disp = np.asarray(ptsT, dtype=np.float64) - pts0
    c = np.ones(len(pts0), dtype=np.float64) if conf is None else np.asarray(conf, dtype=np.float64)
    tree = cKDTree(pts0)
    d, ii = tree.query(np.asarray(query_pts, dtype=np.float64), k=min(k, len(pts0)))
    d = np.atleast_2d(d)
    ii = np.atleast_2d(ii)
    yy = np.arange(gh, dtype=np.float32) + 0.5
    xx = np.arange(gw, dtype=np.float32) + 0.5
    sg = sigma_px / 832.0 * gw
    for i in range(N):
        di, idxi = d[i], ii[i]
        ok = (di < radius) & (idxi < len(pts0))
        if not ok.any():
            continue
        w = c[idxi[ok]] / (di[ok] ** 2 + 25.0)
        if w.sum() <= 0:
            continue
        dd = (disp[idxi[ok]] * w[:, None]).sum(0) / w.sum()
        cx = (query_pts[i, 0] + dd[0]) / 832.0 * gw
        cy = (query_pts[i, 1] + dd[1]) / 480.0 * gh
        out[i] = np.exp(-((xx[None, :] - cx) ** 2 + (yy[:, None] - cy) ** 2) / (2 * sg**2))
    return out


def build_motion_prior(pair, cand, p0, grid, sigma_px: float = 40.0):
    from scipy.ndimage import center_of_mass

    gh, gw = grid
    H, W = pair.M0.shape
    out = np.zeros((len(p0), gh, gw), dtype=np.float32)

    def centroids(M):
        labs = np.unique(M)
        labs = labs[labs > 0]
        cs = center_of_mass(M > 0, labels=M, index=labs) if len(labs) else []
        return {int(label): (float(c[1]), float(c[0])) for label, c in zip(labs, cs)}

    try:
        c0 = centroids(pair.M0)
        cT = centroids(pair.MT)
    except Exception:
        return out

    for i, c in enumerate(cand):
        if not len(c.src_regions) or not len(c.tgt_regions):
            continue

        sizes0 = np.bincount(pair.M0.ravel())
        s_lab = int(
            max(c.src_regions, key=lambda label: sizes0[label] if label < len(sizes0) else 0)
        )
        t_lab = int(c.tgt_regions[0])
        if s_lab not in c0 or t_lab not in cT:
            continue
        sx, sy = c0[s_lab]
        tx, ty = cT[t_lab]
        cx = p0[i, 0] + (tx - sx)
        cy = p0[i, 1] + (ty - sy)

        gx, gy = cx / W * gw, cy / H * gh
        yy = np.arange(gh, dtype=np.float32) + 0.5
        xx = np.arange(gw, dtype=np.float32) + 0.5
        sg = sigma_px / W * gw
        out[i] = np.exp(-((xx[None, :] - gx) ** 2 + (yy[:, None] - gy) ** 2) / (2 * sg**2))
    return out


def _pack_scene(pair, scale: float = 1.0):
    gh, gw, C = pair.F0.shape

    def one(F):
        return np.asarray(F, dtype=np.float32).reshape(gh, gw, C) / scale

    return np.stack([one(pair.F0), one(pair.FT)], axis=0).astype(np.float32)


def build_features_from_pair(pair, f0, p0, cfg=None):
    cfg = cfg if cfg is not None else candidates.CandidateConfig()
    cands = candidates.build_candidates(pair, p0, cfg)

    grid = pair.feat_grid
    gh, gw = grid
    N = len(p0)
    corr = np.zeros((N, gh, gw), dtype=np.float32)
    cand = np.zeros((N, gh, gw), dtype=np.bool_)
    smap = np.zeros((N, gh, gw), dtype=np.float32)
    pat0 = np.zeros((N, PATCH, PATCH), dtype=np.float32)
    nsrc = np.zeros(N, dtype=np.int32)
    n_tgt = np.zeros(N, dtype=np.int32)
    fb = np.zeros(N, dtype=np.bool_)

    gray0 = sp.to_gray(f0).astype(np.float32) / 255.0
    prior = build_motion_prior(pair, cands, p0, grid)

    sg_prior = build_sg_prior(
        getattr(pair, "pts0", None),
        getattr(pair, "ptsT", None),
        getattr(pair, "conf", None),
        p0,
        grid,
    )
    for i, c in enumerate(cands):
        corr[i] = corr_map(pair.F0, pair.FT, p0[i])
        cand[i] = downsample_mask_to_grid(c.mask, grid)
        smap[i] = build_score_map(pair, c.tgt_regions, c.scores, grid)
        pat0[i] = crop_patch(gray0, p0[i])
        nsrc[i] = len(c.src_regions)
        n_tgt[i] = len(c.tgt_regions)
        fb[i] = c.used_fallback

        if not cand[i].any():
            cand[i] = True

    return dict(
        p0=np.asarray(p0, dtype=np.float32),
        corr=corr,
        cand=cand,
        score_map=smap,
        patch0=pat0,
        motion_prior=prior,
        sg_prior=sg_prior,
        n_src=nsrc,
        n_tgt=n_tgt,
        used_fallback=fb,
        feat_grid=np.array(grid, dtype=np.int32),
        scene=_pack_scene(pair),
    )


def build_online_inputs(
    f0,
    fT,
    extractor,
    matcher=None,
    num_points: int = 157,
    top_k: int = 5,
    dilate: int = 24,
    neighbor_radius: int = 4,
    seed: int = 0,
):
    """Sample ink points on the first drawing and match them to the last drawing."""

    ink0 = sp.ink_mask(f0)
    ys, xs = np.where(ink0)
    if len(xs) < 8:
        raise RuntimeError(f"Too few dark pixels in the first drawing: {len(xs)}")
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    n = min(int(num_points), len(pts))
    idx = np.sort(sp.farthest_point_sampling(pts, n, rng=np.random.default_rng(seed)))
    p0 = pts[idx]

    pair = (
        matcher(f0, fT) if matcher is not None else regions.compute_region_pair(f0, fT, extractor)
    )
    cfg = candidates.CandidateConfig(top_k=top_k, dilate=dilate, neighbor_radius=neighbor_radius)
    out = build_features_from_pair(pair, f0, p0, cfg)
    out["backend"] = str(getattr(pair, "backend", "dinov2"))
    return out
