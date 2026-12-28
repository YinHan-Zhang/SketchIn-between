# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Trajectory sampling, visibility gating and feature transport."""

import torch

SKIP_ZERO = False


def get_pos_emb(
    pos_k: torch.Tensor,
    pos_emb_dim: int,
    theta_func: callable = lambda i, d: torch.pow(
        10000, torch.mul(2, torch.div(i.to(torch.float32), d))
    ),
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    assert pos_emb_dim % 2 == 0, "The dimension of position embeddings must be even."
    pos_k = pos_k.to(device, dtype)
    if SKIP_ZERO:
        pos_k = pos_k + 1
    batch_size = pos_k.size(0)

    denominator = torch.arange(0, pos_emb_dim // 2, device=device, dtype=dtype)

    denominator_expanded = denominator.view(1, -1).expand(batch_size, -1)

    thetas = theta_func(denominator_expanded, pos_emb_dim)

    pos_k_expanded = pos_k.view(-1, 1).to(dtype)
    sin_thetas = torch.sin(torch.div(pos_k_expanded, thetas))
    cos_thetas = torch.cos(torch.div(pos_k_expanded, thetas))

    pos_emb = torch.cat([sin_thetas, cos_thetas], dim=-1)

    return pos_emb


def create_pos_feature_map(
    pred_tracks: torch.Tensor,  # [T, N, 2]
    pred_visibility: torch.Tensor,  # [T, N]
    downsample_ratios: list[int],
    height: int,
    width: int,
    pos_emb_dim: int,
    track_num: int = -1,
    t_down_strategy: str = "sample",
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    dtype: torch.dtype = torch.float32,
):
    assert t_down_strategy in ["sample", "average"], (
        "Invalid strategy for downsampling time dimension."
    )

    t, n, _ = pred_tracks.shape
    t_down, h_down, w_down = downsample_ratios
    feature_map = torch.zeros(
        (t - 1) // t_down + 1,
        height // h_down,
        width // w_down,
        pos_emb_dim,
        device=device,
        dtype=dtype,
    )
    track_pos = -torch.ones(n, (t - 1) // t_down + 1, 2, dtype=torch.long)

    if track_num == -1:
        track_num = n

    tracks_idx = torch.randperm(n)[:track_num]
    tracks = pred_tracks[:, tracks_idx]
    visibility = pred_visibility[:, tracks_idx]
    tracks_embs = get_pos_emb(
        torch.randperm(n)[:track_num], pos_emb_dim, device=device, dtype=dtype
    )

    for t_idx in range(0, t, t_down):
        if t_down_strategy == "sample" or t_idx == 0:
            cur_tracks = tracks[t_idx]  # [N, 2]
            cur_visibility = visibility[t_idx]
        else:
            cur_tracks = tracks[t_idx : t_idx + t_down].mean(dim=0)
            cur_visibility = torch.any(visibility[t_idx : t_idx + t_down], dim=0)

        for i in range(track_num):
            if (
                not cur_visibility[i]
                or cur_tracks[i][0] < 0
                or cur_tracks[i][1] < 0
                or cur_tracks[i][0] >= width
                or cur_tracks[i][1] >= height
            ):
                continue
            x, y = cur_tracks[i]
            x, y = int(x // w_down), int(y // h_down)
            feature_map[t_idx // t_down, y, x] += tracks_embs[i]
            track_pos[i, t_idx // t_down, 0], track_pos[i, t_idx // t_down, 1] = y, x

    return feature_map, track_pos


def create_track_pos_cont(
    pred_tracks: torch.Tensor,
    pred_visibility: torch.Tensor,  # [T, N] bool
    downsample_ratios: list,
    height: int,
    width: int,
    t_down_strategy: str = "sample",
    device=None,
    dtype: torch.dtype = torch.float32,
):
    assert t_down_strategy in ["sample", "average"], "Invalid strategy."
    t, n, _ = pred_tracks.shape
    t_down, h_down, w_down = downsample_ratios
    t_len = (t - 1) // t_down + 1
    lat_h, lat_w = height // h_down, width // w_down

    dev = device if device is not None else pred_tracks.device
    xs = pred_tracks[..., 0].to(device=dev, dtype=dtype) / float(w_down)  # [T,N]
    ys = pred_tracks[..., 1].to(device=dev, dtype=dtype) / float(h_down)
    vis = pred_visibility.to(device=dev).bool()

    if t_down_strategy == "sample" or t_down == 1:
        xs, ys, vis = xs[::t_down][:t_len], ys[::t_down][:t_len], vis[::t_down][:t_len]
    else:
        pad = (-t) % t_down
        if pad:
            xs = torch.cat([xs, xs[-1:].expand(pad, n)], dim=0)
            ys = torch.cat([ys, ys[-1:].expand(pad, n)], dim=0)
            vis = torch.cat([vis, vis[-1:].expand(pad, n)], dim=0)
        xs = xs[: (t_len - 1) * t_down].reshape(t_len - 1, t_down, n).mean(dim=1)
        ys = ys[: (t_len - 1) * t_down].reshape(t_len - 1, t_down, n).mean(dim=1)
        vis = vis[: (t_len - 1) * t_down].reshape(t_len - 1, t_down, n).any(dim=1)
        xs = torch.cat(
            [pred_tracks[0, :, 0].to(device=dev, dtype=dtype).unsqueeze(0) / float(w_down), xs]
        )
        ys = torch.cat(
            [pred_tracks[0, :, 1].to(device=dev, dtype=dtype).unsqueeze(0) / float(h_down), ys]
        )
        vis = torch.cat([pred_visibility[0].to(device=dev).bool().unsqueeze(0), vis])

    ok = (xs >= 0) & (ys >= 0) & (xs < lat_w) & (ys < lat_h) & vis
    pos = torch.stack([ys, xs], dim=-1)
    pos = torch.where(ok.unsqueeze(-1), pos, torch.full_like(pos, -1.0))
    return pos.transpose(0, 1).contiguous(), ok.transpose(0, 1).contiguous()


def _bilinear_gather(
    vae_feature: torch.Tensor, b_idx: torch.Tensor, t_idx: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    _, c, _, h, w = vae_feature.shape
    y = pos[:, 0].clamp(0, h - 1)
    x = pos[:, 1].clamp(0, w - 1)
    y0, x0 = torch.floor(y).long(), torch.floor(x).long()
    y1, x1 = (y0 + 1).clamp(max=h - 1), (x0 + 1).clamp(max=w - 1)
    wy, wx = y - y0.to(y.dtype), x - x0.to(x.dtype)

    def g(yy, xx):
        return vae_feature[b_idx, :, t_idx, yy, xx]

    return (
        g(y0, x0) * ((1 - wy) * (1 - wx))[:, None]
        + g(y0, x1) * ((1 - wy) * wx)[:, None]
        + g(y1, x0) * (wy * (1 - wx))[:, None]
        + g(y1, x1) * (wy * wx)[:, None]
    )


BIDIR_MODES = ("none", "blend", "switch")


@torch.no_grad()
def endpoint_consistency(
    f0: torch.Tensor,
    fT: torch.Tensor,
    tracks: torch.Tensor,
    visibility: torch.Tensor,
    downsample_ratios,
    radius: int = 1,
    center: bool = True,
):
    _, h_down, w_down = downsample_ratios
    _, h, w = f0.shape
    dev = f0.device
    f0 = f0.float()
    fT = fT.to(dev).float()
    if center:
        f0 = f0 - f0.mean(dim=(1, 2), keepdim=True)
        fT = fT - fT.mean(dim=(1, 2), keepdim=True)
    tr = tracks.to(dev).float()
    vis = visibility.to(dev).bool()
    x0 = torch.floor(tr[0, :, 0] / w_down).long()
    y0 = torch.floor(tr[0, :, 1] / h_down).long()
    xT = torch.floor(tr[-1, :, 0] / w_down).long()
    yT = torch.floor(tr[-1, :, 1] / h_down).long()
    valid = (
        vis[0]
        & vis[-1]
        & (x0 >= 0)
        & (x0 < w)
        & (y0 >= 0)
        & (y0 < h)
        & (xT >= 0)
        & (xT < w)
        & (yT >= 0)
        & (yT < h)
    )
    a = torch.nn.functional.normalize(
        f0[:, y0.clamp(0, h - 1), x0.clamp(0, w - 1)].float(), dim=0
    )  # [C,N]
    best = torch.full((tr.shape[1],), -2.0, device=dev)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            yy, xx = yT + dy, xT + dx
            inb = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            b = torch.nn.functional.normalize(
                fT[:, yy.clamp(0, h - 1), xx.clamp(0, w - 1)].float(), dim=0
            )
            c = (a * b).sum(0)
            best = torch.where(inb, torch.maximum(best, c), best)
    best = torch.where(valid, best, torch.full_like(best, float("nan")))
    return best, valid


def consistency_gate(
    tracks: torch.Tensor,
    visibility: torch.Tensor,
    f0: torch.Tensor,  # [C, h, w]
    fT: torch.Tensor,  # [C, h, w]
    downsample_ratios,
    thr: float,
    keep_frac: float = 0.75,
    radius: int = 1,
):
    vis = visibility.clone().bool()
    if thr <= 0:
        return vis, {"cend_low": 0.0, "cend_mean": float("nan")}
    c, valid = endpoint_consistency(f0, fT, tracks, vis, downsample_ratios, radius)
    low = valid & (c < thr)
    F_ = vis.shape[0]
    f_cut = int(round(keep_frac * (F_ - 1)))
    low = low.to(vis.device)
    vis[f_cut + 1 :, low] = False
    nv = int(valid.sum())
    return vis, {
        "cend_low": float(low.sum()) / max(nv, 1),
        "cend_mean": float(c[valid].mean()) if nv else float("nan"),
    }


def bidir_weight(t_idx: torch.Tensor, t_len: int, mode: str) -> torch.Tensor:
    if mode not in ("blend", "switch"):
        raise ValueError(f"Expected blend or switch, received {mode!r}")
    s = t_idx.float() / float(max(t_len - 1, 1))
    if mode == "switch":
        s = (s >= 0.5).float()
    return s


def replace_feature(
    vae_feature: torch.Tensor,  # [B, C', T', H', W']
    track_pos: torch.Tensor,  # [B, N, T', 2]
    skip_last: bool = False,
    perm: torch.Tensor = None,
    tail_feature: torch.Tensor = None,
    bidir: str = "none",
) -> torch.Tensor:
    b, _, t, h, w = vae_feature.shape
    assert b == track_pos.shape[0], "Batch size mismatch."
    n = track_pos.shape[1]
    use_bidir = tail_feature is not None and bidir != "none"

    if perm is None:
        perm = torch.randperm(n, device=track_pos.device)
    track_pos = track_pos[:, perm, :, :]

    hi = t - 1 if skip_last else t
    current_pos = track_pos[:, :, 1:hi, :]  # [B, N, hi-1, 2]

    mask = (
        (current_pos[..., 0] >= 0)
        & (current_pos[..., 1] >= 0)
        & (current_pos[..., 0] < h)
        & (current_pos[..., 1] < w)
    )  # [B, N, hi-1]

    valid_indices = mask.nonzero(as_tuple=False)
    num_valid = valid_indices.shape[0]

    if num_valid == 0:
        return vae_feature

    batch_idx = valid_indices[:, 0]
    track_idx = valid_indices[:, 1]
    t_rel = valid_indices[:, 2]
    t_target = t_rel + 1

    h_target = current_pos[batch_idx, track_idx, t_rel, 0].long()
    w_target = current_pos[batch_idx, track_idx, t_rel, 1].long()

    h_source = track_pos[batch_idx, track_idx, 0, 0].long()
    w_source = track_pos[batch_idx, track_idx, 0, 1].long()

    valid_source = (h_source >= 0) & (w_source >= 0) & (h_source < h) & (w_source < w)
    valid_idx = valid_source.nonzero(as_tuple=True)[0]

    if len(valid_idx) == 0:
        return vae_feature

    batch_idx = batch_idx[valid_idx]
    track_idx = track_idx[valid_idx]
    t_target = t_target[valid_idx]
    h_target = h_target[valid_idx]
    w_target = w_target[valid_idx]
    h_source = h_source[valid_idx]
    w_source = w_source[valid_idx]

    src_features = vae_feature[batch_idx, :, 0, h_source, w_source]
    if use_bidir:
        h_end = track_pos[batch_idx, track_idx, -1, 0].long()
        w_end = track_pos[batch_idx, track_idx, -1, 1].long()
        end_ok = (h_end >= 0) & (w_end >= 0) & (h_end < h) & (w_end < w)
        tail = tail_feature[batch_idx, :, h_end.clamp(0, h - 1), w_end.clamp(0, w - 1)]
        dev = src_features.device
        s = (bidir_weight(t_target, t, bidir) * end_ok.float()).to(
            device=dev, dtype=src_features.dtype
        )[:, None]
        src_features = (1 - s) * src_features + s * tail.to(dev, src_features.dtype)
    # Resolve repeated indices with the last valid track in shuffled order.

    target_key = ((batch_idx * t + t_target) * h + h_target) * w + w_target
    order = torch.argsort(target_key, stable=True)
    sorted_key = target_key[order]
    last = torch.ones_like(sorted_key, dtype=torch.bool)
    last[:-1] = sorted_key[:-1] != sorted_key[1:]
    keep = order[last]
    vae_feature[batch_idx[keep], :, t_target[keep], h_target[keep], w_target[keep]] = src_features[
        keep
    ]

    return vae_feature
