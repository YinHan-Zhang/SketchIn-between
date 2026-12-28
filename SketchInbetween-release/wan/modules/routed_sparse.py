# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Share key-block routes across each query block."""

import math

import torch


def validate_inputs(q, k, v, block, keep_ratio):
    if torch.is_grad_enabled():
        raise RuntimeError("Routed sparse attention is inference-only")
    if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Requires equal batch-one [B,N,H,D] tensors")
    if block not in (64, 128) or q.shape[-1] not in (64, 128):
        raise ValueError("Supported block/head dimensions:64,128")
    if not 0 < keep_ratio <= 1 or q.shape[1] < 1:
        raise ValueError("Invalid routing budget or sequence length")
    if any(x.device != q.device for x in (k, v)):
        raise ValueError("Device mismatch")


def route_blocks(q, k, keep_ratio, block=64, trajectory_prior=None):
    from .routed_sparse_kernel import pool_blocks

    n = q.shape[1]
    count = math.ceil(n / block)
    keep = max(1, math.ceil(count * keep_ratio))
    qp = pool_blocks(q, block)
    kp = pool_blocks(k, block)
    scores = torch.bmm(qp, kp.transpose(1, 2))
    from .trajectory_routes import select_routes

    return select_routes(scores, keep, trajectory_prior)


def sparse_attention(q, k, v, keep_ratio=0.5, block=64, trajectory_prior=None):
    validate_inputs(q, k, v, block, keep_ratio)
    if not q.is_cuda:
        raise ValueError("CUDA tensors required")
    from .routed_sparse_kernel import attend_blocks

    dtype = v.dtype if v.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

    output_dtype = q.dtype
    q, k, v = (x.to(dtype) for x in (q, k, v))
    routes = route_blocks(q, k, keep_ratio, block, trajectory_prior)
    return attend_blocks(q, k, v, routes, block).to(output_dtype)
