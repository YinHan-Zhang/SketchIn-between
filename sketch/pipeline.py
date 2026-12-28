"""Single-device inference with optional intermediate observations."""

import random

import numpy as np
import torch
from PIL import Image

from .conditioning import encode_condition
from .pixels import lineart_neg_prompt, to_model_frame, to_u8
from .tracks import Tracker
from .weights import CONDITION, attach_adapter, load_predictor

STEPS = 30
SHIFT = 3.0
GUIDANCE = 3.0


def load_models(base, weights):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Inference requires a BF16-capable CUDA GPU")
    from wan.configs import SKETCHINBETWEEN_CONFIGS
    from wan.sketchinbetween import SketchInbetween

    torch.cuda.set_device(0)
    pipe = SketchInbetween(
        config=SKETCHINBETWEEN_CONFIGS["sketchinbetween-i2v"],
        checkpoint_dir=str(base),
        device_id=0,
    )
    pipe.model = attach_adapter(pipe.model, weights / "lora.pt")
    device = torch.device("cuda:0")
    return pipe, Tracker(load_predictor(weights / "traj.pt").to(device), device)


@torch.no_grad()
def interpolate(pipe, tracker, frames, prompt, seed, attention):
    """Only the endpoints enter the trajectory predictor."""
    first, last = frames[0], frames[45]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    tracks, visibility = tracker(first, last)
    if (
        tracks.ndim != 3
        or tracks.shape[0] != 49
        or tracks.shape[-1] != 2
        or visibility.shape != tracks.shape[:2]
        or not np.isfinite(tracks).all()
    ):
        raise ValueError("Invalid motion prediction")
    sparse = attention == "sparse"
    with torch.inference_mode():
        observations = None
        if len(frames) > 2:
            inputs = {
                i: torch.from_numpy(img.copy()).permute(2, 0, 1).float().to(pipe.device) / 127.5 - 1
                for i, img in sorted(frames.items())
            }
            observations = encode_condition(pipe.vae, inputs)
        video = pipe.generate(
            input_prompt=prompt,
            img=Image.fromarray(first),
            last_frame=to_model_frame(last),
            track=tracks.copy(),
            track_visibility=visibility.copy(),
            frame_num=49,
            sampling_steps=STEPS,
            shift=SHIFT,
            guide_scale=GUIDANCE,
            seed=seed,
            n_prompt=lineart_neg_prompt(pipe.sample_neg_prompt),
            observations=observations,
            **CONDITION,
            sparse_keep_ratio=0.5 if sparse else None,
            sparse_trajectory_fraction=0.125 if sparse else 0.0,
        )
        if video.shape != (3, 49, 480, 832) or not torch.isfinite(video).all():
            raise RuntimeError("Unexpected decoder output")
        return to_u8(video[:, :46])
