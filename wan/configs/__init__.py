# Adapted for standalone SketchInbetween inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"


from .sketchinbetween_14B import sketchinbetween_14B

SKETCHINBETWEEN_CONFIGS = {"sketchinbetween-i2v": sketchinbetween_14B}

SIZE_CONFIGS = {
    "720*1280": (720, 1280),
    "1280*720": (1280, 720),
    "480*832": (480, 832),
    "832*480": (832, 480),
    "1024*1024": (1024, 1024),
}

MAX_AREA_CONFIGS = {
    "720*1280": 720 * 1280,
    "1280*720": 1280 * 720,
    "480*832": 480 * 832,
    "832*480": 832 * 480,
}

SUPPORTED_SIZES = {"sketchinbetween-i2v": ("480*832", "832*480")}
