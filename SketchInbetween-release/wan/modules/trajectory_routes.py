# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Route attention between visible cells on the same trajectory."""

import hashlib
import math

import torch


def trajectory_block_prior(track_pos, grid, patch_size, keep_ratio, fraction=0.125, block=64):
    if not 0 < fraction <= 0.5 or not 0 < keep_ratio <= 1:
        raise ValueError("Invalid trajectory quota or attention budget")
    if len(grid) != 3 or len(patch_size) != 3 or patch_size[0] != 1:
        raise ValueError("Only temporal patch size one is supported")
    frames, height, width = map(int, grid)
    if min(frames, height, width, *patch_size, block) < 1:
        raise ValueError("Invalid token grid")
    if track_pos.ndim != 3 or track_pos.shape[1:] != (frames, 2):
        raise ValueError("Expected [tracks, latent_frames, 2] VAE y,x positions")
    if track_pos.dtype not in (torch.int32, torch.int64):
        raise ValueError("Conditioning track cells must be integral")
    # Accumulate integer votes on CPU for deterministic routing.
    pos = track_pos.detach().to(device="cpu", dtype=torch.int64)
    valid = (
        (pos >= 0).all(-1)
        & (pos[..., 0] < height * patch_size[1])
        & (pos[..., 1] < width * patch_size[2])
    )
    y = torch.div(pos[..., 0], patch_size[1], rounding_mode="floor")
    x = torch.div(pos[..., 1], patch_size[2], rounding_mode="floor")
    t = torch.arange(frames).unsqueeze(0)
    ids = ((t * height + y) * width + x) // block
    count = math.ceil(frames * height * width / block)
    keep = max(1, math.ceil(count * keep_ratio))
    quota = min(max(0, keep - 1), math.ceil(keep * fraction))

    pairs = ids[:, :, None] * count + ids[:, None, :]
    mask = valid[:, :, None] & valid[:, None, :] & (ids[:, :, None] != ids[:, None, :])
    votes = torch.bincount(pairs[mask], minlength=count * count).view(count, count)
    votes.fill_diagonal_(0)
    # Break ties by block index.
    chosen = votes.argsort(dim=-1, descending=True, stable=True)[:, :quota]
    prior = torch.zeros((count, count), dtype=torch.bool)
    if quota:
        prior.scatter_(1, chosen, votes.gather(1, chosen) > 0)
    stats = dict(
        prior_sha256=hashlib.sha256(prior.numpy().tobytes()).hexdigest(),
        track_pos_sha256=hashlib.sha256(pos.numpy().tobytes()).hexdigest(),
        fraction=fraction,
        block_size=block,
        blocks=count,
        retained_blocks=keep,
        max_prior_blocks=quota,
        valid_track_samples=int(valid.sum()),
        tracks=int(pos.shape[0]),
        covered_query_blocks=int(prior.any(-1).sum()),
        selected_edges=int(prior.sum()),
        candidate_edges=int((votes > 0).sum()),
    )
    return prior, stats


def select_routes(scores, keep, trajectory_prior=None):
    """Reserve self and trajectory blocks within the routing budget."""

    count = scores.shape[-1]
    if scores.ndim != 3 or scores.shape[-2] != count or not 1 <= keep <= count:
        raise ValueError("Invalid pooled score shape or route budget")
    scores.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
    if trajectory_prior is not None:
        if trajectory_prior.shape != (count, count) or trajectory_prior.dtype != torch.bool:
            raise ValueError("Prior must match pooled block grid")

        scores.masked_fill_(trajectory_prior.unsqueeze(0), float("inf"))
    return scores.topk(keep, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
