# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Construct candidate masks using nearby source regions and top target matches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common import geo
from ..common.config import (
    DEFAULT_CANDIDATE_DILATE,
    DEFAULT_GLOBAL_FALLBACK,
    DEFAULT_QUERY_NEIGHBOR_RADIUS,
    DEFAULT_TOP_K_REGIONS,
)
from .regions import RegionPair


@dataclass
class CandidateSet:
    point_idx: int
    src_regions: np.ndarray
    tgt_regions: np.ndarray
    scores: np.ndarray
    mask: np.ndarray
    used_fallback: bool


@dataclass
class CandidateConfig:
    top_k: int = DEFAULT_TOP_K_REGIONS
    dilate: int = DEFAULT_CANDIDATE_DILATE
    neighbor_radius: int = DEFAULT_QUERY_NEIGHBOR_RADIUS
    global_fallback: bool = DEFAULT_GLOBAL_FALLBACK
    min_score: float = -0.2


def build_nearest_region_map(M: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    region = M > 0
    if not region.any():
        return np.zeros_like(M)
    _, idx = distance_transform_edt(~region, return_indices=True)
    return M[idx[0], idx[1]]


def neighbor_regions(
    M: np.ndarray, nearest: np.ndarray, pts: np.ndarray, radius: int
) -> list[np.ndarray]:
    direct = geo.neighbor_labels(M, pts, radius=radius)
    h, w = M.shape
    yx = geo.to_index(np.asarray(pts, dtype=np.float32))
    out = []
    for i, d in enumerate(direct):
        y0, x0 = int(yx[i, 0]), int(yx[i, 1])
        ys = np.clip(y0 + geo.disk_offsets(radius)[:, 0], 0, h - 1)
        xs = np.clip(x0 + geo.disk_offsets(radius)[:, 1], 0, w - 1)
        nb = np.unique(nearest[ys, xs])
        vals = np.unique(np.concatenate([d, nb]))
        out.append(vals[vals > 0])
    return out


def build_candidate(
    pair: RegionPair,
    query_pt: np.ndarray,
    cfg: CandidateConfig,
    point_idx: int = 0,
    nearest0: np.ndarray | None = None,
) -> CandidateSet:
    p = np.asarray(query_pt, dtype=np.float32).reshape(1, 2)

    if nearest0 is None:
        nearest0 = build_nearest_region_map(pair.M0)
    src = neighbor_regions(pair.M0, nearest0, p, radius=cfg.neighbor_radius)[0]

    tgt_scores: dict[int, float] = {}
    K0 = pair.S.shape[0] - 1
    for a in src:
        if a > K0:
            continue
        row = pair.S[a]
        order = np.argsort(-row)[: cfg.top_k]
        for b in order:
            if b <= 0:
                continue
            s = float(row[b])
            if s < cfg.min_score:
                continue
            if b not in tgt_scores or s > tgt_scores[b]:
                tgt_scores[b] = s

    used_fallback = False
    if len(tgt_scores) == 0:
        all_t = np.unique(pair.MT)
        all_t = all_t[all_t > 0]
        tgt_scores = {int(b): 0.0 for b in all_t}
        used_fallback = True
        if cfg.global_fallback:
            mask = np.ones_like(pair.MT, dtype=bool)
            return CandidateSet(point_idx, src, all_t, np.zeros(len(all_t)), mask, True)

    tgt = np.array(sorted(tgt_scores, key=lambda b: -tgt_scores[b]), dtype=np.int32)
    scores = np.array([tgt_scores[int(b)] for b in tgt], dtype=np.float32)

    masks = [pair.MT == int(b) for b in tgt]
    mask = geo.mask_union(masks) if masks else np.zeros_like(pair.MT, dtype=bool)
    if cfg.dilate > 0:
        mask = geo.dilate_mask(mask, cfg.dilate)

    return CandidateSet(point_idx, src, tgt, scores, mask, used_fallback)


def build_candidates(
    pair: RegionPair, query_pts: np.ndarray, cfg: CandidateConfig | None = None
) -> list[CandidateSet]:
    cfg = cfg or CandidateConfig()
    nearest0 = build_nearest_region_map(pair.M0)
    return [build_candidate(pair, q, cfg, i, nearest0=nearest0) for i, q in enumerate(query_pts)]
