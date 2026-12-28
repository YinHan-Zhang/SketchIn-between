# Adapted for standalone SketchInbetween inference. See NOTICE.
# Copyright 2024-2025 Wan-Move Training Module
"""LoRA (Low-Rank Adaptation) implementation for Wan-Move model."""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


@dataclass
class LoRAConfig:
    """Configuration for LoRA layers."""

    rank: int = 64
    alpha: float = 64.0
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: [
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.o",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.o",
            "cross_attn.k_img",
            "cross_attn.v_img",
            "ffn.0",
            "ffn.2",
        ]
    )
    use_rslora: bool = False
    init_lora_weights: str = "gaussian"


class LoRALinear(nn.Module):
    def __init__(
        self,
        original_linear: nn.Linear,
        rank: int = 64,
        alpha: float = 64.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
        init_weights: str = "gaussian",
    ):
        super().__init__()
        self.original_linear = original_linear
        self.rank = rank
        self.alpha = alpha
        self.use_rslora = use_rslora

        if use_rslora:
            self.scaling = alpha / math.sqrt(rank)
        else:
            self.scaling = alpha / rank

        in_features = original_linear.in_features
        out_features = original_linear.out_features
        dtype = original_linear.weight.dtype
        device = original_linear.weight.device

        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        self.lora_A = nn.Linear(in_features, rank, bias=False, dtype=dtype, device=device)
        self.lora_B = nn.Linear(rank, out_features, bias=False, dtype=dtype, device=device)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._init_weights(init_weights)

    def _init_weights(self, init_type: str):
        """Initialize LoRA weights."""
        if init_type == "gaussian":
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        elif init_type == "zeros":
            nn.init.zeros_(self.lora_A.weight)
            nn.init.zeros_(self.lora_B.weight)
        else:
            raise ValueError(f"Unknown init type: {init_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.original_linear(x)

        lora_out = self.lora_B(self.lora_A(self.dropout(x)))
        return result + self.scaling * lora_out

    def merge_weights(self) -> nn.Linear:
        merged = nn.Linear(
            self.original_linear.in_features,
            self.original_linear.out_features,
            bias=self.original_linear.bias is not None,
            device=self.original_linear.weight.device,
            dtype=self.original_linear.weight.dtype,
        )

        delta_w = self.scaling * (self.lora_B.weight @ self.lora_A.weight)
        merged.weight.data = self.original_linear.weight.data + delta_w.to(
            self.original_linear.weight.dtype
        )

        if self.original_linear.bias is not None:
            merged.bias.data = self.original_linear.bias.data

        return merged


def inject_lora_into_model(
    model: nn.Module,
    config: LoRAConfig,
) -> Tuple[nn.Module, Dict[str, LoRALinear]]:
    lora_modules = {}

    def should_apply_lora(full_name: str) -> bool:
        """Check if LoRA should be applied to this layer."""
        for target in config.target_modules:
            if target in full_name:
                return True
        return False

    for block_idx, block in enumerate(model.blocks):
        for proj_name in ["q", "k", "v", "o"]:
            full_name = f"blocks.{block_idx}.self_attn.{proj_name}"
            if should_apply_lora(full_name):
                original = getattr(block.self_attn, proj_name)
                if isinstance(original, nn.Linear):
                    lora_layer = LoRALinear(
                        original,
                        rank=config.rank,
                        alpha=config.alpha,
                        dropout=config.dropout,
                        use_rslora=config.use_rslora,
                        init_weights=config.init_lora_weights,
                    )
                    setattr(block.self_attn, proj_name, lora_layer)
                    lora_modules[full_name] = lora_layer

        for proj_name in ["q", "k", "v", "o", "k_img", "v_img"]:
            full_name = f"blocks.{block_idx}.cross_attn.{proj_name}"
            if should_apply_lora(full_name):
                if hasattr(block.cross_attn, proj_name):
                    original = getattr(block.cross_attn, proj_name)
                    if isinstance(original, nn.Linear):
                        lora_layer = LoRALinear(
                            original,
                            rank=config.rank,
                            alpha=config.alpha,
                            dropout=config.dropout,
                            use_rslora=config.use_rslora,
                            init_weights=config.init_lora_weights,
                        )
                        setattr(block.cross_attn, proj_name, lora_layer)
                        lora_modules[full_name] = lora_layer

        for ffn_idx in [0, 2]:
            full_name = f"blocks.{block_idx}.ffn.{ffn_idx}"
            if should_apply_lora(full_name):
                original = block.ffn[ffn_idx]
                if isinstance(original, nn.Linear):
                    lora_layer = LoRALinear(
                        original,
                        rank=config.rank,
                        alpha=config.alpha,
                        dropout=config.dropout,
                        use_rslora=config.use_rslora,
                        init_weights=config.init_lora_weights,
                    )
                    block.ffn[ffn_idx] = lora_layer
                    lora_modules[full_name] = lora_layer

    return model, lora_modules


def load_lora_weights(
    lora_modules: Dict[str, LoRALinear],
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
) -> None:
    for name, module in lora_modules.items():
        a_key = f"{name}.lora_A.weight"
        b_key = f"{name}.lora_B.weight"

        if a_key in state_dict and b_key in state_dict:
            module.lora_A.weight.data = state_dict[a_key].to(module.lora_A.weight.device)
            module.lora_B.weight.data = state_dict[b_key].to(module.lora_B.weight.device)
        elif strict:
            raise KeyError(f"Missing LoRA weights for {name}")


def merge_lora_weights(model: nn.Module, lora_modules: Dict[str, LoRALinear]) -> nn.Module:
    for name, lora_layer in lora_modules.items():
        parts = name.split(".")
        block_idx = int(parts[1])
        module_type = parts[2]
        block = model.blocks[block_idx]
        merged_linear = lora_layer.merge_weights()

        if module_type == "ffn":
            ffn_idx = int(parts[3])
            block.ffn[ffn_idx] = merged_linear
        else:
            proj_name = parts[3]
            attn_module = getattr(block, module_type)
            setattr(attn_module, proj_name, merged_linear)

    return model
