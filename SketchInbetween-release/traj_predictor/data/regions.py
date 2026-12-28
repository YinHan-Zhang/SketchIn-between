# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Extract local features and pool them over line-bounded regions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


class PatchFeatureExtractor:
    def __init__(
        self,
        backend: str = "dinov2",
        device: str = "cuda",
        patch_size: int = 32,
        target_grid: tuple[int, int] | None = None,
    ):
        if backend != "dinov2":
            raise ValueError(f"Unsupported feature backend: {backend}")
        self.backend = backend
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.patch_size = patch_size
        self.target_grid = target_grid
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        local_repo = os.environ.get("SKETCHINBETWEEN_DINO_REPO")
        local_weights = os.environ.get("SKETCHINBETWEEN_DINO_WEIGHTS")
        if not local_repo or not local_weights:
            raise ValueError("Both local DINOv2 source and weights are required")
        if local_repo:
            repo, weights = Path(local_repo), Path(local_weights)
            if not (repo / "hubconf.py").is_file() or not weights.is_file():
                raise FileNotFoundError("Configured local DINO source/weights are missing")

            model = torch.hub.load(
                str(repo), "dinov2_vitb14", source="local", pretrained=False, verbose=False
            )
            state = torch.load(str(weights), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            self._model = model
        self._model.eval().to(self.device)
        return self._model

    @torch.no_grad()
    def __call__(self, img: np.ndarray, partner: np.ndarray | None = None) -> np.ndarray:
        m = self._load()
        H, W = img.shape[:2]
        p = 14
        gh, gw = H // p, W // p
        hh, ww = gh * p, gw * p
        x = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)
        x = torch.nn.functional.interpolate(
            x[None], size=(hh, ww), mode="bilinear", align_corners=False
        )
        x = (x / 255.0 - 0.5) / 0.5
        x = x.to(self.device)
        out = m.forward_features(x)["x_norm_patchtokens"]  # [1, gh*gw, C]
        C = out.shape[-1]
        return out[0].reshape(gh, gw, C).float().cpu().numpy()

    @torch.no_grad()
    def pair_features(self, img0: np.ndarray, imgT: np.ndarray):
        return self(img0), self(imgT)


def _watershed_fast(dist: np.ndarray, markers: np.ndarray, ink: np.ndarray):
    try:
        import cv2
    except ImportError:
        return None
    try:
        img = (255.0 * (1.0 - dist / max(dist.max(), 1e-6))).astype(np.uint8)
        img3 = np.stack([img, img, img], axis=-1)
        m = np.ascontiguousarray(markers.astype(np.int32))
        cv2.watershed(img3, m)
        lab = m.copy()
        lab[lab == -1] = 0
        lab[ink] = 0
        return lab
    except Exception:
        return None


def _find_markers(dist: np.ndarray, ink: np.ndarray, smooth: int = 9, max_regions: int = 40):
    from scipy.ndimage import label, maximum_filter, uniform_filter

    d = uniform_filter(dist, size=smooth) if smooth > 1 else dist
    mx = maximum_filter(d, size=smooth)
    peaks = (d == mx) & (dist > 1.5) & (~ink)
    lab, n = label(peaks)
    if n == 0:
        return np.zeros(dist.shape, dtype=np.int32), 0

    if n > max_regions:
        idx = np.arange(1, n + 1)
        heights = np.zeros(n + 1, dtype=np.float32)
        np.maximum.at(heights, lab.ravel(), dist.ravel())
        keep = set(idx[np.argsort(-heights[1:])[:max_regions]].tolist())
        mask = np.isin(lab, list(keep))
        lab = lab * mask
        lab, n = label(lab > 0)
    return lab.astype(np.int32), int(n)


def _merge_small_regions(lab: np.ndarray, min_size: int) -> np.ndarray:
    K = int(lab.max())
    if K <= 1:
        return lab
    sizes = np.bincount(lab.ravel(), minlength=K + 1)

    adj = np.zeros((K + 1, K + 1), dtype=np.int32)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = lab
        b = np.roll(np.roll(lab, dy, axis=0), dx, axis=1)
        if dy > 0:
            b[:dy, :] = 0
        elif dy < 0:
            b[dy:, :] = 0
        if dx > 0:
            b[:, :dx] = 0
        elif dx < 0:
            b[:, dx:] = 0
        m = (a > 0) & (b > 0) & (a != b)
        adj_flat = np.bincount(
            a[m].astype(np.int64) * (K + 1) + b[m].astype(np.int64), minlength=(K + 1) * (K + 1)
        )
        adj += adj_flat.reshape(K + 1, K + 1)

    target = np.arange(K + 1)
    order = np.argsort(sizes)
    for i in order:
        if i == 0 or sizes[i] == 0 or sizes[i] >= min_size:
            continue
        nb = adj[i]
        nb[0] = 0
        nb[i] = 0
        if nb.max() <= 0:
            target[i] = 0
            continue

        big = np.where((nb > 0) & (sizes >= min_size))[0]
        if len(big):
            j = big[np.argmax(nb[big])]
        else:
            j = int(np.argmax(nb))
        target[i] = j

        sizes[j] += sizes[i]
        sizes[i] = 0
        adj[j] += adj[i]

    remap = np.zeros(K + 1, dtype=np.int32)
    remap[1:] = target[1:]
    return remap[lab]


def segment_regions(
    ink: np.ndarray,
    min_region_ratio: float = 0.004,
    max_region_ratio: float = 0.98,
    max_regions: int = 40,
    smooth: int = 9,
) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    h, w = ink.shape
    dist = distance_transform_edt(~ink)
    if dist.max() <= 0:
        return np.zeros((h, w), dtype=np.int32)

    markers, n = _find_markers(dist, ink, smooth=smooth, max_regions=max_regions)
    if n == 0:
        return np.zeros((h, w), dtype=np.int32)

    lab = _watershed_fast(dist, markers, ink)
    if lab is None:
        from skimage.segmentation import watershed

        lab = watershed(-dist, markers, mask=(~ink)).astype(np.int32)
    lab = lab.astype(np.int32)

    total = (~ink).sum()
    lab = _merge_small_regions(lab, int(min_region_ratio * total))

    uniq = np.unique(lab)
    uniq = uniq[uniq > 0]
    remap = np.zeros(lab.max() + 1, dtype=np.int32)
    remap[uniq] = np.arange(1, len(uniq) + 1)
    lab = remap[lab]

    sizes = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    for i in np.arange(1, lab.max() + 1):
        if sizes[i] > max_region_ratio * total:
            lab[lab == i] = 0

    uniq = np.unique(lab)
    uniq = uniq[uniq > 0]
    remap = np.zeros(lab.max() + 1, dtype=np.int32)
    remap[uniq] = np.arange(1, len(uniq) + 1)
    return remap[lab].astype(np.int32)


@dataclass
class RegionPair:
    M0: np.ndarray
    MT: np.ndarray
    F0: np.ndarray
    FT: np.ndarray
    S: np.ndarray
    feat_grid: tuple[int, int]
    backend: str

    @property
    def n_regions(self) -> tuple[int, int]:
        return int(self.M0.max()), int(self.MT.max())


def _upsample_grid(feat: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    gh, gw, C = feat.shape
    th, tw = int(grid[0]), int(grid[1])
    if (gh, gw) == (th, tw):
        return feat
    x = torch.from_numpy(np.ascontiguousarray(feat)).permute(2, 0, 1).unsqueeze(0)
    x = torch.nn.functional.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False)
    return x[0].permute(1, 2, 0).numpy().astype(np.float32)


def _region_features(labels: np.ndarray, feat: np.ndarray) -> np.ndarray:
    gh, gw, C = feat.shape
    h, w = labels.shape

    ys = (np.arange(gh) + 0.5) * (h / gh)
    xs = (np.arange(gw) + 0.5) * (w / gw)
    yidx = np.clip(ys.astype(int), 0, h - 1)
    xidx = np.clip(xs.astype(int), 0, w - 1)
    lab_patch = labels[np.ix_(yidx, xidx)]  # [gh, gw]

    K = int(labels.max())
    out = np.zeros((K + 1, C), dtype=np.float32)
    cnt = np.zeros(K + 1, dtype=np.float32)
    flat_lab = lab_patch.reshape(-1)
    flat_feat = feat.reshape(-1, C)
    np.add.at(out, flat_lab, flat_feat)
    np.add.at(cnt, flat_lab, 1.0)
    cnt[cnt == 0] = 1.0
    return out / cnt[:, None]


def compute_region_pair(
    img0: np.ndarray,
    imgT: np.ndarray,
    extractor: PatchFeatureExtractor,
    min_region_ratio: float = 0.004,
) -> RegionPair:
    from .sketch_points import ink_mask

    ink0, inkT = ink_mask(img0), ink_mask(imgT)
    M0 = segment_regions(ink0, min_region_ratio=min_region_ratio)
    MT = segment_regions(inkT, min_region_ratio=min_region_ratio)

    F0, FT = extractor.pair_features(img0, imgT)
    if extractor.target_grid is not None and tuple(F0.shape[:2]) != tuple(extractor.target_grid):
        F0 = _upsample_grid(F0, extractor.target_grid)
        FT = _upsample_grid(FT, extractor.target_grid)

    R0 = _region_features(M0, F0)
    RT = _region_features(MT, FT)

    def norm(x):
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(n, 1e-8)

    S = norm(R0) @ norm(RT).T
    S[:, 0] = -1.0
    S[0, :] = -1.0

    return RegionPair(
        M0=M0, MT=MT, F0=F0, FT=FT, S=S, feat_grid=F0.shape[:2], backend=extractor.backend
    )
