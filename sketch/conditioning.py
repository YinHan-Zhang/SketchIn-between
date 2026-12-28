"""Encode keyframes with four mask channels per latent time cell."""

from typing import Mapping

import torch


def motion_frames(model_frames: int, tail_full: bool = True):
    if model_frames < 5 or (model_frames - 1) % 4:
        raise ValueError("Wan temporal encoding requires model_frames=4n+1, n>=1")
    return model_frames - 3 if tail_full else model_frames


def check_indices(indices, model_frames, tail_full=True):
    last = motion_frames(model_frames, tail_full) - 1
    keys = list(indices)
    if any(type(i) is not int for i in keys) or len(set(keys)) != len(keys):
        raise ValueError("Keyframe indices must be unique integers")
    if not keys or min(keys) != 0 or max(keys) != last:
        raise ValueError(f"Provide both endpoints 0 and {last}, with all keys in range")
    if not tail_full and any(i >= model_frames - 4 for i in sorted(keys)[1:-1]):
        raise ValueError("The clean-tail cell is reserved; intermediate keys there are unsupported")
    return sorted(keys)


def phase_mask(
    indices, model_frames, height, width, *, tail_full=True, device=None, dtype=torch.float32
):
    keys = check_indices(indices, model_frames, tail_full)
    pixels = torch.zeros(1, model_frames, height, width, device=device, dtype=dtype)
    pixels[:, keys] = 1
    if tail_full:
        pixels[:, model_frames - 4 :] = 1
    expanded = torch.cat([pixels[:, :1].repeat_interleave(4, dim=1), pixels[:, 1:]], dim=1)
    return expanded.reshape(1, -1, 4, height, width).transpose(1, 2)[0]


def build_vae_inputs(keyframes: Mapping[int, torch.Tensor], model_frames=49, tail_full=True):
    keys = check_indices(keyframes, model_frames, tail_full)
    first, last = keyframes[0], keyframes[keys[-1]]
    if first.ndim != 3 or first.shape[0] != 3 or not first.is_floating_point():
        raise ValueError("Expected normalized float RGB keyframes [3,H,W]")
    for frame in keyframes.values():
        if frame.shape != first.shape or frame.device != first.device or frame.dtype != first.dtype:
            raise ValueError("All keyframes must share shape/device/dtype")
        if not torch.isfinite(frame).all() or frame.min() < -1 or frame.max() > 1:
            raise ValueError("Keyframes must be finite RGB in [-1,1]")

    sparse = torch.zeros(3, model_frames, *first.shape[1:], device=first.device, dtype=first.dtype)
    for index in keys[:-1]:
        sparse[:, index] = keyframes[index]
    clean_tail = torch.cat(
        [first[:, None], last[:, None].expand(-1, model_frames - 1, -1, -1)], dim=1
    )
    return sparse, clean_tail


@torch.no_grad()
def encode_condition(vae, keyframes, model_frames=49, tail_full=True):
    sparse, tail = build_vae_inputs(keyframes, model_frames, tail_full)
    y = vae.encode([sparse])[0].clone()
    y[:, -1] = vae.encode([tail])[0][:, -1]
    if y.ndim != 4 or y.shape[1] != (model_frames - 1) // 4 + 1:
        raise ValueError("Unexpected VAE temporal shape")
    mask = phase_mask(
        keyframes, model_frames, *y.shape[-2:], tail_full=tail_full, device=y.device, dtype=y.dtype
    )
    return y, mask


def apply_observations(base_condition, observed_y, observed_mask, soft_y=None):
    """Apply observations to both guidance branches after trajectory warping."""

    if base_condition.ndim != 4 or observed_y.shape != base_condition[4:].shape:
        raise ValueError("Condition/latent dimensions differ")
    if observed_mask.shape != base_condition[:4].shape:
        raise ValueError("Condition/mask dimensions differ")
    y = observed_y.to(device=base_condition.device, dtype=base_condition.dtype)
    mask = observed_mask.to(device=base_condition.device, dtype=base_condition.dtype)
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Observation mask must be binary")
    if not torch.equal(mask[:, [0, -1]], base_condition[:4, [0, -1]]):
        raise ValueError("Endpoint mask policy differs from the parent model")
    anchors = mask.bool().any(dim=0)
    anchors = anchors.clone()
    anchors[0] = False
    anchors[-1] = False
    if not anchors.any():
        return base_condition, soft_y
    if soft_y is not None and soft_y.shape != y.shape:
        raise ValueError("Soft trajectory condition shape differs")
    features = torch.where(anchors[None], y.detach(), base_condition[4:])
    result = torch.cat([torch.maximum(base_condition[:4], mask), features], dim=0)
    soft = torch.where(anchors[None], y.detach(), soft_y) if soft_y is not None else None
    return result, soft
