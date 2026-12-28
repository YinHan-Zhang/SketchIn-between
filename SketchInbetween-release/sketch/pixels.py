# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Convert RGB frames and prepare line-art prompts."""

import numpy as np
import torch


def to_u8(video: torch.Tensor) -> np.ndarray:
    """Convert normalized CTHW video to uint8 THWC using truncation."""
    v = video.detach().float().cpu().clamp(-1, 1)
    v = (v * 0.5 + 0.5) * 255.0
    v = v.permute(1, 2, 3, 0).numpy().astype(np.uint8)
    return v


def to_model_frame(frame_u8: np.ndarray) -> torch.Tensor:
    """Convert an RGB image to normalized CHW."""
    return torch.from_numpy(np.ascontiguousarray(frame_u8)).permute(2, 0, 1).float() / 127.5 - 1


LINEART_NEG_EXTRA = (
    "彩色，色彩鲜艳，偏色，偏黄，偏暖，颜色变化，背景颜色变化，背景变暗，背景变亮，闪烁，"
)


LINEART_NEG_DROP = ("整体发灰，",)


def lineart_neg_prompt(base: str) -> str:
    """Adapt the native negative prompt for monochrome line drawings."""
    for w in LINEART_NEG_DROP:
        base = base.replace(w, "")
    return LINEART_NEG_EXTRA + base
