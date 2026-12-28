# Adapted for standalone SketchInbetween inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
from easydict import EasyDict

from .shared_config import wan_shared_cfg

sketchinbetween_14B = EasyDict(__name__="Config: SketchInbetween 14B")
sketchinbetween_14B.update(wan_shared_cfg)
sketchinbetween_14B.sample_neg_prompt = "镜头晃动，" + sketchinbetween_14B.sample_neg_prompt

sketchinbetween_14B.t5_checkpoint = "models_t5_umt5-xxl-enc-bf16.pth"
sketchinbetween_14B.t5_tokenizer = "google/umt5-xxl"


sketchinbetween_14B.clip_model = "clip_xlm_roberta_vit_h_14"
sketchinbetween_14B.clip_dtype = torch.float16
sketchinbetween_14B.clip_checkpoint = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
sketchinbetween_14B.clip_tokenizer = "xlm-roberta-large"


sketchinbetween_14B.vae_checkpoint = "Wan2.1_VAE.pth"
sketchinbetween_14B.vae_stride = (4, 8, 8)


sketchinbetween_14B.patch_size = (1, 2, 2)
sketchinbetween_14B.dim = 5120
sketchinbetween_14B.ffn_dim = 13824
sketchinbetween_14B.freq_dim = 256
sketchinbetween_14B.num_heads = 40
sketchinbetween_14B.num_layers = 40
sketchinbetween_14B.window_size = (-1, -1)
sketchinbetween_14B.qk_norm = True
sketchinbetween_14B.cross_attn_norm = True
sketchinbetween_14B.eps = 1e-6
