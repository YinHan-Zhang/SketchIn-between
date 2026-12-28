# Adapted for standalone SketchInbetween inference. See NOTICE.
"""DINOv2 region similarity fused with SuperGlue point correspondence votes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import regions
from .candidates import build_nearest_region_map

DEFAULT_ALPHA = 0.5
DEFAULT_MAX_KEYPOINTS = 2048
DEFAULT_KEYPOINT_THRESHOLD = 0.002


class SuperGlueMatcher:
    def __init__(
        self,
        weights: str = "indoor",
        device: str = "cuda",
        max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
        keypoint_threshold: float = DEFAULT_KEYPOINT_THRESHOLD,
        match_threshold: float = 0.2,
        sinkhorn_iters: int = 20,
    ):
        from ..third_party.SuperGluePretrainedNetwork.models.matching import Matching

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = (
            Matching(
                {
                    "superpoint": {
                        "nms_radius": 4,
                        "keypoint_threshold": keypoint_threshold,
                        "max_keypoints": max_keypoints,
                    },
                    "superglue": {
                        "weights": weights,
                        "sinkhorn_iterations": sinkhorn_iters,
                        "match_threshold": match_threshold,
                    },
                }
            )
            .eval()
            .to(self.device)
        )

    @torch.no_grad()
    def match(self, img0: np.ndarray, imgT: np.ndarray):
        def to_tensor(im):
            g = np.asarray(im, dtype=np.float32)
            if g.ndim == 3:
                g = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
            return (torch.from_numpy(g) / 255.0)[None, None].to(self.device)

        pred = self.net({"image0": to_tensor(img0), "image1": to_tensor(imgT)})
        k0 = pred["keypoints0"][0].cpu().numpy()
        kT = pred["keypoints1"][0].cpu().numpy()
        m = pred["matches0"][0].cpu().numpy()
        conf = pred["matching_scores0"][0].cpu().numpy()
        ok = m > -1
        if not ok.any():
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))
        return k0[ok], kT[m[ok]], conf[ok]


@dataclass
class MatchResult:
    M0: np.ndarray
    MT: np.ndarray
    F0: np.ndarray
    FT: np.ndarray
    S: np.ndarray
    S_dino: np.ndarray
    S_sg: np.ndarray
    feat_grid: tuple[int, int]
    backend: str = "dinov2+superglue"
    pts0: np.ndarray | None = None
    ptsT: np.ndarray | None = None
    conf: np.ndarray | None = None

    @property
    def n_regions(self) -> tuple[int, int]:
        return int(self.M0.max()), int(self.MT.max())


def _sample(map2d: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = map2d.shape
    yx = np.rint(np.asarray(pts, dtype=np.float32)).astype(np.int64)
    y = np.clip(yx[:, 1], 0, h - 1)
    x = np.clip(yx[:, 0], 0, w - 1)
    return map2d[y, x]


def vote_regions(pts0, ptsT, conf, near0, nearT, K0, KT) -> np.ndarray:
    S = np.zeros((K0 + 1, KT + 1), dtype=np.float64)
    if len(pts0) == 0:
        return S
    r, t = _sample(near0, pts0), _sample(nearT, ptsT)
    ok = (r > 0) & (t > 0)
    if not ok.any():
        return S
    np.add.at(S, (r[ok], t[ok]), np.asarray(conf, dtype=np.float64)[ok])
    return S


def row_minmax(S: np.ndarray) -> np.ndarray:
    M = S[1:, 1:]
    if M.size == 0:
        return S.astype(np.float64)
    lo, hi = M.min(1, keepdims=True), M.max(1, keepdims=True)
    out = np.full(S.shape, -1.0, dtype=np.float64)
    out[1:, 1:] = (M - lo) / np.maximum(hi - lo, 1e-9)
    return out


class RegionMatcher:
    def __init__(
        self,
        device: str = "cuda",
        alpha: float = DEFAULT_ALPHA,
        use_superglue: bool = True,
        sg_weights: str = "indoor",
        max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
        keypoint_threshold: float = DEFAULT_KEYPOINT_THRESHOLD,
        min_region_ratio: float = 0.004,
        extractor=None,
    ):
        self.alpha = alpha
        self.min_region_ratio = min_region_ratio
        if extractor is None:
            extractor = regions.PatchFeatureExtractor(
                backend="dinov2", device=device, target_grid=(34, 59)
            )
        self.extractor = extractor
        if not use_superglue:
            raise ValueError("This pipeline requires SuperGlue")
        self.sg = SuperGlueMatcher(sg_weights, device, max_keypoints, keypoint_threshold)

    def __call__(self, img0: np.ndarray, imgT: np.ndarray) -> MatchResult:
        pair = regions.compute_region_pair(
            img0, imgT, self.extractor, min_region_ratio=self.min_region_ratio
        )

        M0, MT = pair.M0, pair.MT
        K0, KT = pair.n_regions
        S_dino = pair.S.astype(np.float64)

        pts0 = ptsT = conf = None
        S_sg = np.zeros_like(S_dino)
        if self.sg is not None:
            pts0, ptsT, conf = self.sg.match(img0, imgT)
            S_sg = vote_regions(
                pts0, ptsT, conf, build_nearest_region_map(M0), build_nearest_region_map(MT), K0, KT
            )

        S = (
            (self.alpha * row_minmax(S_sg) + (1 - self.alpha) * row_minmax(S_dino))
            if self.sg is not None
            else S_dino
        )

        for M in (S, S_dino, S_sg):
            M[:, 0] = -1.0
            M[0, :] = -1.0

        return MatchResult(
            M0=M0,
            MT=MT,
            F0=pair.F0,
            FT=pair.FT,
            S=S,
            S_dino=S_dino,
            S_sg=S_sg,
            feat_grid=pair.feat_grid,
            backend=("dinov2+superglue" if self.sg is not None else "dinov2"),
            pts0=pts0,
            ptsT=ptsT,
            conf=conf,
        )
