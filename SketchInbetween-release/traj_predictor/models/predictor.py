# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Trajectory prediction with a sampled motion prior."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.config import IMAGE_H, IMAGE_W, N_FRAMES
from .flow_field import BasisFieldNet, sample_fields
from .spline import sin_basis


def norm_xy(xy, w: float = float(IMAGE_W), h: float = float(IMAGE_H)):
    return torch.stack([xy[..., 0] / w * 2 - 1, xy[..., 1] / h * 2 - 1], dim=-1)


class SharedCNN(nn.Module):
    def __init__(self, in_ch: int = 3, hid: int = 128):
        super().__init__()
        c1, c2 = max(16, hid * 3 // 8), max(32, hid * 3 // 4)
        chans = [c1, c2, hid, hid, hid]
        layers, prev = [], in_ch
        for c in chans:
            layers += [nn.Conv2d(prev, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            prev = c
        self.net = nn.Sequential(*layers)
        self.widths = tuple(chans)

    def forward(self, x):
        return self.net(x)


class LocalLineEncoder(nn.Module):
    def __init__(self, patch: int = 24, out_dim: int = 64, hid: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, hid, 3, padding=1),
            nn.BatchNorm2d(hid),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        dim = hid * (patch // 4) * (patch // 4)
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x):
        return self.proj(self.net(x))


class EndpointHead(nn.Module):
    def __init__(
        self,
        grid=(34, 59),
        patch: int = 24,
        hid: int = 128,
        local_dim: int = 64,
        use_prior: bool = True,
        n_field: int = 0,
        win: int = 7,
    ):
        super().__init__()
        self.grid = tuple(grid)
        self.use_prior = use_prior
        self.n_field = int(n_field)
        self.win = int(win)
        in_ch = (4 if use_prior else 3) + self.n_field
        self.cnn = SharedCNN(in_ch=in_ch, hid=hid)
        self.heat = nn.Conv2d(hid, 1, 1)
        self.local = LocalLineEncoder(patch=patch, out_dim=local_dim)

        self.local_feat = nn.Sequential(nn.Conv2d(hid, 8, 1), nn.ReLU(inplace=True))

        self.offset = nn.Sequential(
            nn.Linear(hid + local_dim + 2 + 1 + 8 * self.win * self.win, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

        nn.init.normal_(self.offset[-1].weight, std=1e-2)
        nn.init.zeros_(self.offset[-1].bias)
        self.match = nn.Sequential(
            nn.Linear(hid + 1, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, corr, cand, smap, patch0, p0, prior=None, field=None):
        B, N, gh, gw = corr.shape
        chans = [corr, cand.float(), smap]
        if self.use_prior:
            chans.append(torch.zeros_like(corr) if prior is None else prior)
        if self.n_field:
            chans.append(torch.zeros_like(corr) if field is None else field)
        x = torch.stack(chans, dim=2)  # [B,N,in_ch,gh,gw]
        x = x.reshape(B * N, x.shape[2], gh, gw)
        feat = self.cnn(x)
        logits = self.heat(feat).squeeze(1)

        cand_f = cand.reshape(B * N, gh, gw)
        masked = logits.masked_fill(~cand_f, -1e9)
        prob = torch.softmax(masked.reshape(B * N, -1), dim=-1).reshape(B * N, gh, gw)

        dev = prob.device
        ys = torch.arange(gh, device=dev, dtype=torch.float32) + 0.5
        xs = torch.arange(gw, device=dev, dtype=torch.float32) + 0.5
        gy = (prob.sum(dim=2) * ys).sum(-1)
        gx = (prob.sum(dim=1) * xs).sum(-1)
        H, W = float(self.grid[0]), float(self.grid[1])
        coarse = torch.stack([gx / W * 832.0, gy / H * 480.0], dim=-1)
        coarse = coarse.reshape(B, N, 2)

        w = self.win
        r = w // 2
        cell_x = 832.0 / float(gw)
        cell_y = 480.0 / float(gh)
        ys = (torch.arange(w, device=dev, dtype=torch.float32) - r) * cell_y
        xs = (torch.arange(w, device=dev, dtype=torch.float32) - r) * cell_x
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        samp = coarse.reshape(B * N, 1, 1, 2) + torch.stack([gx, gy], dim=-1).reshape(1, w, w, 2)
        grid_n = torch.stack([samp[..., 0] / 832.0 * 2 - 1, samp[..., 1] / 480.0 * 2 - 1], dim=-1)

        loc_logits = F.grid_sample(
            logits.unsqueeze(1), grid_n, mode="bilinear", align_corners=False, padding_mode="border"
        )
        lp = torch.softmax(loc_logits.reshape(B * N, -1), dim=-1).reshape(B * N, w, w)
        off_x = (lp.sum(1) * xs).sum(-1)
        off_y = (lp.sum(2) * ys).sum(-1)

        fine = coarse + torch.stack([off_x, off_y], dim=-1).reshape(B, N, 2)
        lf = F.grid_sample(
            feat, grid_n, mode="bilinear", align_corners=False, padding_mode="border"
        )
        local_flat = self.local_feat(lf).flatten(1)

        loc = self.local(patch0.reshape(B * N, 1, patch0.shape[-2], patch0.shape[-1]))
        pooled = (feat * prob.unsqueeze(1)).flatten(2).sum(-1)
        smax = smap.reshape(B * N, gh, gw).flatten(1).max(-1).values.unsqueeze(-1)

        off_in = torch.cat([pooled, loc, norm_xy(fine).reshape(B * N, 2), smax, local_flat], dim=-1)
        offset = self.offset(off_in).reshape(B, N, 2)
        c_logit = self.match(torch.cat([pooled, smax], dim=-1)).reshape(B, N)

        return {
            "heat_logits": logits.reshape(B, N, gh, gw),
            "heat_prob": prob.reshape(B, N, gh, gw),
            "coarse_xy": coarse,
            "fine_xy": fine,
            "offset": offset,
            "pT_hat": fine + offset,
            "c_match": torch.sigmoid(c_logit),
            "emb": pooled.reshape(B, N, -1),
        }


def sincos_pos2d(p0, dim, w: float = 832.0, h: float = 480.0, max_freq: float = 64.0):
    dev, dt = p0.device, p0.dtype
    n = max(dim // 4, 1)
    k = torch.arange(n, device=dev, dtype=dt)
    freq = max_freq ** (k / max(n - 1, 1))
    xs = p0[..., 0:1] / w * (2 * math.pi) * freq
    ys = p0[..., 1:2] / h * (2 * math.pi) * freq
    out = torch.cat([torch.sin(xs), torch.cos(xs), torch.sin(ys), torch.cos(ys)], dim=-1)
    if out.shape[-1] < dim:
        out = torch.cat([out, out.new_zeros(*out.shape[:-1], dim - out.shape[-1])], -1)
    return out[..., :dim]


class ConfAttnBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult), nn.ReLU(inplace=True), nn.Linear(dim * ff_mult, dim)
        )
        self.conf_scale = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)

    def forward(self, x, conf=None, key_padding_mask=None):
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B,H,N,D]
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        if conf is not None:
            attn = attn + self.conf_scale * torch.log(conf.clamp_min(1e-3))[:, None, None, :]
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], -1e4)
        o = (torch.softmax(attn, dim=-1) @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(o)
        x = x + self.ff(self.norm2(x))
        return x


class SceneAggregator(nn.Module):
    def __init__(self, dim: int, n_layers: int = 2, n_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ConfAttnBlock(dim, n_heads=n_heads, ff_mult=ff_mult) for _ in range(n_layers)]
        )
        self.scene_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.scene_token, std=0.02)

        self.pos_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.pos_proj.weight)
        nn.init.zeros_(self.pos_proj.bias)

    def forward(self, emb, p0=None, conf=None, key_padding_mask=None):
        B, N, d = emb.shape
        if p0 is not None:
            emb = emb + self.pos_proj(sincos_pos2d(p0, d))
        tok = self.scene_token.expand(B, 1, d)
        h = torch.cat([tok, emb], dim=1)  # [B, N+1, d]
        mask, cf = None, None
        if key_padding_mask is not None:
            pad0 = torch.zeros(B, 1, dtype=torch.bool, device=emb.device)
            mask = torch.cat([pad0, key_padding_mask], dim=1)
        if conf is not None:
            cf = torch.cat([torch.ones(B, 1, device=emb.device, dtype=conf.dtype), conf], dim=1)
        for blk in self.blocks:
            h = blk(h, conf=cf, key_padding_mask=mask)
        return h[:, 1:], h[:, 0]


class VideoLatentEncoder(nn.Module):
    def __init__(self, in_dim: int, hid: int, z_dim: int):
        super().__init__()
        self.z_dim = int(z_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, hid),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(hid, self.z_dim)
        self.fc_lv = nn.Linear(hid, self.z_dim)
        nn.init.zeros_(self.fc_mu.weight)
        nn.init.zeros_(self.fc_mu.bias)


class ChordShapeHead(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        emb_dim: int,
        n_mode: int,
        hid: int = 256,
        l0: float = 16.0,
        chord_s=(0.25, 0.5, 0.75),
        z_dim: int = 0,
        beta_scale: float = 32.0,
    ):
        super().__init__()
        self.n_mode = int(n_mode)
        self.l0 = float(l0)
        self.z_dim = int(z_dim)
        self.beta_scale = float(beta_scale)
        self.register_buffer(
            "chord_s", torch.tensor(chord_s, dtype=torch.float32), persistent=False
        )
        in_dim = 3 * feat_dim + emb_dim + 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, hid),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(hid, self.n_mode * 2)

        nn.init.normal_(self.head.weight, std=1e-2)
        nn.init.zeros_(self.head.bias)
        if self.z_dim > 0:
            self.zmod = nn.Linear(self.z_dim, hid)
            nn.init.normal_(self.zmod.weight, std=0.1)
            nn.init.zeros_(self.zmod.bias)

    def forward(self, feat, p0, pT, emb, z=None):
        B, N = p0.shape[:2]
        d = pT - p0
        nd = d.norm(dim=-1, keepdim=True)  # [B,N,1]

        u = d / nd.clamp(min=1e-3)
        u_perp = torch.stack([-u[..., 1], u[..., 0]], dim=-1)
        gate = (nd / (nd + self.l0)).to(d.dtype)
        s = self.chord_s.to(p0.dtype)
        mids = p0[:, None] + s[None, :, None, None] * d[:, None]  # [B,S,N,2]
        pts = torch.cat([p0[:, None], pT[:, None], mids], dim=1)  # [B,2+S,N,2]
        S2 = pts.shape[1]
        f = sample_fields(feat.permute(0, 2, 3, 1), pts.reshape(B, S2 * N, 2))
        f = f.reshape(B, S2, N, -1)
        geo = torch.cat(
            [d[..., 0:1] / IMAGE_W, d[..., 1:2] / IMAGE_H, torch.log1p(nd / self.l0)], dim=-1
        )
        x = torch.cat([f[:, 0], f[:, 1], f[:, 2:].mean(1), emb, geo], dim=-1)
        h = self.mlp(x)
        if self.z_dim > 0:
            if z is None:
                z = torch.zeros(B, self.z_dim, device=x.device, dtype=x.dtype)
            h = h + self.zmod(z)[:, None, :]
        beta = self.head(h).reshape(B, N, self.n_mode, 2) * self.beta_scale
        return gate[..., None] * (
            beta[..., 0:1] * u[:, :, None] + beta[..., 1:2] * u_perp[:, :, None]
        )


class PredictorOutput(NamedTuple):
    pT_hat: torch.Tensor  # [B,N,2]
    c_match: torch.Tensor  # [B,N]
    tracks: torch.Tensor  # [B,T,N,2]
    coeffs: torch.Tensor  # [B,N,M,2]
    heat_prob: torch.Tensor  # [B,N,gh,gw]
    heat_logits: torch.Tensor
    visibility: torch.Tensor  # [B,T,N]


class TrajPredictor(nn.Module):
    def __init__(
        self,
        grid=(34, 59),
        patch: int = 24,
        hid: int = 128,
        local_dim: int = 64,
        num_frames: int = N_FRAMES,
        use_prior: bool = True,
        n_mode: int = 2,
        use_scene: bool = True,
        use_conf: bool = True,
        scene_dim: int = 768,
        shape_source: str = "chord",
        shape_grid=(16, 28),
        coef_scale: float = 16.0,
        shape_detach_emb: bool = True,
        n_field: int = 0,
        z_dim: int = 0,
        z_kmode: int = 4,
    ):
        super().__init__()
        self.shape_source = str(shape_source)
        self.use_prior = use_prior
        self.use_scene = use_scene
        self.use_conf = use_conf

        self.detach_endpoint_for_motion = True
        self.n_mode = int(n_mode)
        self.num_frames = num_frames
        self.scene_dim = int(scene_dim)
        self.shape_detach_emb = bool(shape_detach_emb)

        self.spatial_shape = None
        self.chord_shape = None
        if self.shape_source in ("spatial", "chord"):
            self.spatial_shape = BasisFieldNet(
                in_dim=self.scene_dim,
                hid=hid,
                out_grid=shape_grid,
                n_mode=self.n_mode,
                coef_scale=coef_scale,
            )

        self.z_dim = int(z_dim)
        self.z_kmode = int(min(z_kmode, self.n_mode))
        self.latent_enc = None
        if self.z_dim > 0 and self.shape_source == "chord":
            self.latent_enc = VideoLatentEncoder(
                in_dim=2 * self.z_kmode, hid=max(64, hid // 2), z_dim=self.z_dim
            )
        if self.shape_source == "chord":
            self.chord_shape = ChordShapeHead(
                feat_dim=hid, emb_dim=hid, n_mode=self.n_mode, hid=hid, z_dim=self.z_dim
            )

        self.n_field = int(n_field)
        self.endpoint = EndpointHead(
            grid=grid,
            patch=patch,
            hid=hid,
            local_dim=local_dim,
            use_prior=use_prior,
            n_field=self.n_field,
        )

        s = torch.linspace(0.0, 1.0, num_frames, dtype=torch.float32)
        self.register_buffer("s", s)

        self.register_buffer("PHI", torch.from_numpy(sin_basis(s.numpy(), self.n_mode)).float())

        self.scene_agg = None
        if use_scene:
            self.scene_agg = SceneAggregator(dim=hid, n_layers=2, n_heads=4)
            self.offset2 = nn.Sequential(
                nn.Linear(hid + 2 + 1, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 2),
            )

            nn.init.normal_(self.offset2[-1].weight, std=1e-2)
            nn.init.zeros_(self.offset2[-1].bias)

        self.vis_head = nn.Sequential(
            nn.Linear(hid + 1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_frames),
        )

    def forward(
        self,
        corr,
        cand,
        smap,
        patch0,
        p0,
        prior=None,
        valid=None,
        ep=None,
        scene=None,
        field=None,
        z=None,
    ):
        B, N = p0.shape[0], p0.shape[1]
        if ep is None:
            ep = self.endpoint(corr, cand, smap, patch0, p0, prior=prior, field=field)

        emb = ep["emb"]
        pT_hat = ep["pT_hat"]
        if self.scene_agg is not None:
            pad = None if valid is None else ~valid
            emb2, _scene_tok = self.scene_agg(
                emb,
                p0=p0,
                conf=(ep["c_match"].detach() if self.use_conf else None),
                key_padding_mask=pad,
            )
            delta = self.offset2(
                torch.cat([emb2, norm_xy(ep["coarse_xy"]), ep["c_match"].unsqueeze(-1)], dim=-1)
            )
            pT_hat = ep["pT_hat"] + delta
            emb = emb2

        pTm = pT_hat
        if self.detach_endpoint_for_motion:
            pTm = pTm.detach()

        if self.latent_enc is not None:
            if z is None:
                z = p0.new_zeros(B, self.z_dim)
            z = z.to(p0.dtype)

        coeffs = p0.new_zeros(B, N, self.n_mode, 2)
        if self.spatial_shape is not None and scene is not None:
            feat = self.spatial_shape.features(scene)
            sf = self.spatial_shape.field_from_features(feat)
            coeffs = coeffs + self.spatial_shape.coeffs_at(sf, p0)

            has = (scene.flatten(1).abs().amax(dim=1) > 0).to(coeffs.dtype)
            if self.chord_shape is not None:
                e = emb.detach() if self.shape_detach_emb else emb
                coeffs = coeffs + self.chord_shape(feat, p0, pTm, e, z=z)
            coeffs = coeffs * has[:, None, None, None]

        tracks = self.eval_spline(p0.float(), pTm, coeffs)
        vis_logit = self.vis_head(torch.cat([emb, ep["c_match"].unsqueeze(-1)], dim=-1))
        vis = torch.sigmoid(vis_logit).permute(0, 2, 1)  # [B,T,N]

        return PredictorOutput(
            pT_hat=pT_hat,
            c_match=ep["c_match"],
            tracks=tracks,
            coeffs=coeffs,
            heat_prob=ep["heat_prob"],
            heat_logits=ep["heat_logits"],
            visibility=vis,
        )

    def set_z_prior(self, mean, cov):
        """Use the exported trajectory prior for sampling."""
        mean = torch.as_tensor(mean, dtype=torch.float32)
        cov = torch.as_tensor(cov, dtype=torch.float32)
        chol = torch.linalg.cholesky(cov + 1e-6 * torch.eye(cov.shape[0]))
        self.register_buffer("z_prior_mean", mean, persistent=False)
        self.register_buffer("z_prior_chol", chol, persistent=False)

    def sample_z(self, n: int, temperature: float = 1.0):
        dev = self.PHI.device
        eps = torch.randn(n, self.z_dim, device=dev) * temperature
        if getattr(self, "z_prior_chol", None) is not None:
            return self.z_prior_mean.to(dev) + eps @ self.z_prior_chol.to(dev).T
        return eps

    def deploy_z(self, n: int = 1, temperature: float = 1.0):
        """Draw one latent per clip from the exported trajectory prior."""

        dev = self.PHI.device
        m = getattr(self, "z_prior_mean", None)
        if m is None:
            if not getattr(self, "_warned_no_prior", False):
                import warnings

                warnings.warn("Missing motion prior. Using zeros.")
                self._warned_no_prior = True
            return torch.zeros(n, self.z_dim, device=dev)
        if temperature == 0:
            return m.to(dev).reshape(1, -1).expand(n, -1).clone()
        return self.sample_z(n, temperature)

    def eval_spline(self, p0, pT, coeffs):
        """Add a learned motion residual to linear endpoint interpolation."""
        s = self.s.to(p0.device)
        basis = self.PHI.to(p0.device)
        base = (1 - s)[:, None, None] * p0[:, None] + s[:, None, None] * pT[:, None]
        return base + torch.einsum("tk,bnkc->btnc", basis, coeffs)
