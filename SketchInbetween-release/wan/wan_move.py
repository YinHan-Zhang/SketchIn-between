# Adapted from SketchTraj / SketchInbetween, Wan-Move and Wan for standalone inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import gc
import logging
import math
import os
import random
import sys
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torchvision.transforms.functional as TF
from tqdm import tqdm

from .modules.clip import CLIPModel
from .modules.model import WanModel
from .modules.t5 import T5EncoderModel
from .modules.trajectory import create_pos_feature_map, replace_feature
from .modules.vae import WanVAE
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


class WanMove:
    def __init__(
        self,
        config,
        checkpoint_dir,
        device_id=0,
        t5_cpu=False,
        init_on_cpu=True,
    ):
        """Initialize a single-device Wan-Move pipeline from local assets."""
        self.device = torch.device(f"cuda:{device_id}")
        self.config = config
        self.use_usp = False
        self.t5_cpu = t5_cpu
        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype

        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=None,
        )

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = WanVAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint), device=self.device
        )

        self.clip = CLIPModel(
            dtype=config.clip_dtype,
            device=self.device,
            checkpoint_path=os.path.join(checkpoint_dir, config.clip_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.clip_tokenizer),
        )

        logging.info(f"Creating WanModel from {checkpoint_dir}")

        with torch.device("cpu" if init_on_cpu else self.device):
            self.model = WanModel.from_pretrained(
                checkpoint_dir,
                torch_dtype=self.param_dtype,
                low_cpu_mem_usage=False,
                local_files_only=True,
                use_safetensors=True,
            )
        self.model.eval().requires_grad_(False)

        self.sp_size = 1
        if not init_on_cpu:
            self.model.to(self.device)

        self.sample_neg_prompt = config.sample_neg_prompt

    def generate(
        self,
        input_prompt,
        img,
        track,
        track_visibility,
        frame_num=49,
        shift=3.0,
        sampling_steps=30,
        guide_scale=3.0,
        n_prompt="",
        seed=-1,
        offload_model=True,
        last_frame=None,
        bidir="none",
        cend_thr=0.0,
        cend_keep=0.75,
        cend_radius=1,
        tail_full=True,
        sparse_keep_ratio=None,
        sparse_trajectory_fraction=0.0,
        observations=None,
    ):
        """Generate a motion clip from endpoint images and predicted trajectories."""
        if last_frame is None or not tail_full or frame_num != 49:
            raise ValueError("Expected two endpoints and a 49-frame model input")
        if not 0 <= sparse_trajectory_fraction <= 0.5:
            raise ValueError("Trajectory quota must be between zero and 0.5")
        if sparse_trajectory_fraction and sparse_keep_ratio is None:
            raise ValueError("Trajectory routing requires a sparse keep ratio")
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)
        track = torch.from_numpy(track).to(self.device)
        track_visibility = torch.from_numpy(track_visibility).to(self.device)

        track = track[0] if track.ndim == 4 else track
        track_visibility = track_visibility[0] if track_visibility.ndim == 3 else track_visibility

        F = frame_num
        h, w = img.shape[1:]
        lat_h = h // self.vae_stride[1]
        lat_w = w // self.vae_stride[2]

        scale_h = h / img.shape[1]
        scale_w = w / img.shape[2]
        track[..., 0] *= scale_w
        track[..., 1] *= scale_h

        tail_full = bool(tail_full) and last_frame is not None
        if tail_full:
            from .utils.interp_cond import retime_tracks_full_tail

            track, track_visibility = retime_tracks_full_tail(track, track_visibility)
        T_lat = (F - 1) // self.vae_stride[0] + 1
        max_seq_len = T_lat * lat_h * lat_w // (self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            16, T_lat, lat_h, lat_w, dtype=torch.float32, generator=seed_g, device=self.device
        )

        msk = torch.zeros(1, F, lat_h, lat_w, device=self.device)
        msk[:, 0] = 1
        if last_frame is not None:
            msk[:, -1] = 1
            if tail_full:
                msk[:, F - 4 :] = 1
        msk = torch.concat(
            [torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1
        )
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device("cpu"))
            context_null = self.text_encoder([n_prompt], torch.device("cpu"))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        self.clip.model.to(self.device)
        clip_context = self.clip.visual([img[:, None, :, :]])
        if offload_model:
            self.clip.model.cpu()

        _f0 = torch.nn.functional.interpolate(
            img[None].cpu(), size=(h, w), mode="bicubic"
        ).transpose(0, 1)
        if last_frame is not None:
            from .utils.interp_cond import encode_interp_y

            _fT = torch.nn.functional.interpolate(
                last_frame[None].cpu(), size=(h, w), mode="bicubic"
            ).transpose(0, 1)
            y = encode_interp_y(self.vae, _f0, _fT, F, device=self.device)
            tail_src = None
            if bidir != "none" or cend_thr > 0:
                from .utils.interp_cond import encode_tail_src

                tail_src = encode_tail_src(self.vae, _fT, device=self.device)
            if cend_thr > 0:
                from .modules.trajectory import consistency_gate

                track_visibility, _cs = consistency_gate(
                    track,
                    track_visibility,
                    y[:, 0],
                    tail_src,
                    self.vae_stride,
                    cend_thr,
                    keep_frac=cend_keep,
                    radius=cend_radius,
                )
                track_visibility = track_visibility.to(track.device)
        else:
            _y_in = torch.concat([_f0, torch.zeros(3, F - 1, h, w)], dim=1)
            y = self.vae.encode([_y_in.to(self.device)])[0]

        track_feats, track_pos = create_pos_feature_map(
            track,
            track_visibility,
            self.vae_stride,
            h,
            w,
            y.size(0),
            track_num=track_visibility.size(-1),
            device=y.device,
        )
        track_feats = track_feats.permute(3, 0, 1, 2)

        if last_frame is not None:
            edited_y = replace_feature(
                y.unsqueeze(0),
                track_pos.unsqueeze(0),
                skip_last=True,
                tail_feature=(
                    None
                    if (tail_src is None or bidir == "none")
                    else tail_src.unsqueeze(0).to(y.dtype)
                ),
                bidir=bidir,
            )[0]
        y_cond = torch.concat([msk, edited_y], dim=0)
        y_uncond = torch.concat([msk, y])
        if observations is not None:
            from sketch.conditioning import apply_observations

            y_cond, _ = apply_observations(y_cond, *observations)
            y_uncond, _ = apply_observations(y_uncond, *observations)

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, "no_sync", noop_no_sync)

        with torch.amp.autocast("cuda", dtype=self.param_dtype), torch.no_grad(), no_sync():
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            sample_scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
            timesteps = sample_scheduler.timesteps
            latent = noise

            arg_c = {
                "context": [context[0]],
                "clip_fea": clip_context,
                "seq_len": max_seq_len,
                "y": [y_cond],
            }

            arg_null = {
                "context": context_null,
                "clip_fea": clip_context,
                "seq_len": max_seq_len,
                "y": [y_uncond],
            }

            if offload_model:
                torch.cuda.empty_cache()

            self.model.to(self.device)
            from .modules.sparse_session import SparseSession

            trajectory_prior = trajectory_stats = None
            if sparse_trajectory_fraction:
                from .modules.trajectory_routes import trajectory_block_prior

                trajectory_prior, trajectory_stats = trajectory_block_prior(
                    track_pos,
                    (T_lat, lat_h // self.patch_size[1], lat_w // self.patch_size[2]),
                    self.patch_size,
                    sparse_keep_ratio,
                    sparse_trajectory_fraction,
                )
                if trajectory_stats["selected_edges"] == 0:
                    raise ValueError("Sparse routing requires visible trajectory edges")
            with SparseSession(
                self.model,
                sparse_keep_ratio,
                len(timesteps),
                trajectory_prior=trajectory_prior,
                trajectory_stats=trajectory_stats,
            ) as routing:
                for step_index, t in enumerate(tqdm(timesteps)):
                    latent_model_input = [latent.to(self.device)]
                    timestep = [t]

                    timestep = torch.stack(timestep).to(self.device)

                    routing.begin_forward(step_index, "cond")
                    noise_pred_cond = self.model(latent_model_input, t=timestep, dt=None, **arg_c)[
                        0
                    ].to(torch.device("cpu") if offload_model else self.device)
                    if offload_model:
                        torch.cuda.empty_cache()
                    routing.begin_forward(step_index, "uncond")
                    noise_pred_uncond = self.model(
                        latent_model_input, t=timestep, dt=None, **arg_null
                    )[0].to(torch.device("cpu") if offload_model else self.device)
                    if offload_model:
                        torch.cuda.empty_cache()
                    noise_pred = noise_pred_uncond + guide_scale * (
                        noise_pred_cond - noise_pred_uncond
                    )

                    latent = latent.to(torch.device("cpu") if offload_model else self.device)

                    temp_x0 = sample_scheduler.step(
                        noise_pred.unsqueeze(0),
                        t,
                        latent.unsqueeze(0),
                        return_dict=False,
                        generator=seed_g,
                    )[0]
                    latent = temp_x0.squeeze(0)
                    x0 = [latent.to(self.device)]
                    del latent_model_input, timestep
            self.last_sparse_stats = routing.stats()
            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()

            videos = self.vae.decode(x0)

        del noise, latent
        del sample_scheduler
        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        # Restore the endpoints before exporting frames 0 through 45.

        if last_frame is not None:
            v = videos[0]
            v = v.clone()
            v[:, 0] = img.to(v.device, v.dtype)
            v[:, -1] = last_frame.to(v.device, v.dtype)
            if tail_full:
                v[:, F - 4 :] = last_frame.to(v.device, v.dtype)[:, None]
            videos[0] = v

        return videos[0]
