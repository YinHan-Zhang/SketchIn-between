# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Build separate motion and clean-tail VAE inputs."""

from __future__ import annotations

import torch


def _as_clip(x: torch.Tensor) -> torch.Tensor:
    return x[:, None] if x.dim() == 3 else x


def build_interp_y_inputs(f0: torch.Tensor, fT: torch.Tensor, F: int):
    f0, fT = _as_clip(f0), _as_clip(fT)
    zeros = torch.zeros(f0.shape[0], F - 1, *f0.shape[2:], dtype=f0.dtype, device=f0.device)
    x_mid = torch.cat([f0, zeros], dim=1)
    x_tail = torch.cat([f0, fT.expand(-1, F - 1, -1, -1)], dim=1)
    return x_mid, x_tail


def encode_interp_y(vae, f0: torch.Tensor, fT: torch.Tensor, F: int, device=None) -> torch.Tensor:
    x_mid, x_tail = build_interp_y_inputs(f0, fT, F)
    if device is not None:
        x_mid, x_tail = x_mid.to(device), x_tail.to(device)
    y = vae.encode([x_mid])[0]
    y_tail = vae.encode([x_tail])[0]
    y = y.clone()
    y[:, -1] = y_tail[:, -1]
    return y


def encode_tail_src(vae, fT: torch.Tensor, device=None) -> torch.Tensor:
    """Encode the final image alone for backward feature transport."""

    x = _as_clip(fT)[:, :1]
    if device is not None:
        x = x.to(device)
    return vae.encode([x])[0][:, 0]


TAIL_HOLD = 3


def retime_tracks_full_tail(tracks: torch.Tensor, visibility: torch.Tensor):
    """Resample motion onto the first 46 frames and hold the final position."""

    F_ = tracks.shape[0]
    fm = F_ - TAIL_HOLD
    src = torch.arange(fm, device=tracks.device, dtype=torch.float32) * (F_ - 1) / (fm - 1)
    lo = src.floor().long().clamp(0, F_ - 1)
    hi = (lo + 1).clamp(max=F_ - 1)
    w = (src - lo.float()).to(tracks.dtype)[:, None, None]
    moving = tracks[lo] * (1 - w) + tracks[hi] * w  # [fm,N,2]
    hold = tracks[-1:].expand(TAIL_HOLD, -1, -1)
    vis = visibility.bool()
    near = torch.where(w[:, 0, 0] < 0.5, lo, hi)
    vis_m = vis[near]
    return (torch.cat([moving, hold], 0), torch.cat([vis_m, vis[-1:].expand(TAIL_HOLD, -1)], 0))
