# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Spatial motion bases for the trajectory predictor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_W, IMAGE_H = 832.0, 480.0


def sample_fields(
    field: torch.Tensor, x: torch.Tensor, image_wh=(IMAGE_W, IMAGE_H)
) -> torch.Tensor:
    W, H = image_wh
    g = torch.stack([x[..., 0] / W * 2 - 1, x[..., 1] / H * 2 - 1], dim=-1)
    f = field.permute(0, 3, 1, 2)  # [B,C,Gh,Gw]
    out = F.grid_sample(
        f, g.unsqueeze(1), mode="bilinear", align_corners=False, padding_mode="border"
    )
    return out[:, :, 0, :].permute(0, 2, 1)  # [B,N,C]


class _DilatedRes(nn.Module):
    def __init__(self, c: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.bn(self.conv(x)))


class BasisFieldNet(nn.Module):
    def __init__(
        self,
        in_dim: int = 32,
        hid: int = 128,
        out_grid=(8, 14),
        n_mode: int = 2,
        coef_scale: float = 16.0,
        dilations=(1, 2, 4, 8),
    ):
        super().__init__()
        self.out_grid = tuple(out_grid)
        self.n_mode = int(n_mode)
        self.coef_scale = float(coef_scale)
        self.hid = int(hid)
        self.stem = nn.Sequential(
            nn.Conv2d(int(in_dim) * 2, hid, 1), nn.BatchNorm2d(hid), nn.ReLU(inplace=True)
        )
        self.blocks = nn.ModuleList([_DilatedRes(hid, d) for d in dilations])
        self.glob = nn.Linear(hid, hid)
        self.pool = nn.AdaptiveAvgPool2d(self.out_grid)
        self.head = nn.Conv2d(hid, self.n_mode * 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def features(self, scene):
        """Build correspondence features directly from the endpoint drawings."""
        B, _, gh, gw, D = scene.shape
        x = scene.permute(0, 1, 4, 2, 3).reshape(B, 2 * D, gh, gw)
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        g = self.glob(h.mean(dim=(2, 3)))
        return F.relu(h + g[:, :, None, None])

    def field_from_features(self, feat):
        return self.head(self.pool(feat)).permute(0, 2, 3, 1)  # [B,Gh,Gw,K*2]

    def encode(self, scene):
        return self.field_from_features(self.features(scene))

    def coeffs_at(self, field, p0):
        B, N = p0.shape[:2]
        return sample_fields(field, p0).reshape(B, N, self.n_mode, 2) * self.coef_scale

    @staticmethod
    def phi(s: torch.Tensor, K: int) -> torch.Tensor:
        """[T] -> [T,K]，sin(kπt), k=1..K。"""
        k = torch.arange(1, K + 1, device=s.device, dtype=s.dtype)
        return torch.sin(torch.pi * s[:, None] * k[None, :])

    def eval_traj_free(self, field, p0, pT, num_frames: int = 49, s: torch.Tensor | None = None):
        a = self.coeffs_at(field, p0)
        if s is None:
            s = torch.linspace(0.0, 1.0, num_frames, device=p0.device, dtype=p0.dtype)
        base = (1 - s)[:, None, None] * p0[:, None] + s[:, None, None] * pT[:, None]
        return base + torch.einsum("tk,bnkc->btnc", self.phi(s, self.n_mode), a)

    def eval_traj(self, scene, p0, pT, num_frames: int = 49, s: torch.Tensor | None = None):
        return self.eval_traj_free(self.encode(scene), p0, pT, num_frames, s)
