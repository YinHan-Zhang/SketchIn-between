# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Triton block attention using online softmax.

https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pool(
    X,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SN: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    B: tl.constexpr,
    NB: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    n = b * B + tl.arange(0, B)
    d = tl.arange(0, D)
    x = tl.load(X + n[:, None] * SN + h * SH + d[None, :] * SD, n[:, None] < N, other=0).to(
        tl.float32
    )
    mean = tl.sum(x, axis=0) / tl.minimum(B, N - b * B)
    tl.store(Y + (h * NB + b) * D + d, mean)


def pool_blocks(x, block):
    _, n, h, d = x.shape
    nb = triton.cdiv(n, block)
    y = torch.empty((h, nb, d), device=x.device, dtype=x.dtype)
    _pool[(nb, h)](x, y, n, h, d, *x.stride()[1:], block, nb, num_warps=4)
    return y


@triton.jit
def _forward(
    Q,
    K,
    V,
    R,
    output,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    QN: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KN: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
    VN: tl.constexpr,
    VH: tl.constexpr,
    VD: tl.constexpr,
    B: tl.constexpr,
    NB: tl.constexpr,
    KEEP: tl.constexpr,
    SCALE: tl.constexpr,
):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    rows = qb * B + tl.arange(0, B)
    cols = tl.arange(0, B)
    ds = tl.arange(0, D)
    q = tl.load(Q + rows[:, None] * QN + h * QH + ds[None, :] * QD, rows[:, None] < N, other=0)
    m = tl.full((B,), -float("inf"), tl.float32)
    normalizer = tl.zeros((B,), tl.float32)
    acc = tl.zeros((B, D), tl.float32)
    for t in range(KEEP):
        kb = tl.load(R + (h * NB + qb) * KEEP + t)
        keys = kb * B + cols
        k = tl.load(K + keys[None, :] * KN + h * KH + ds[:, None] * KD, keys[None, :] < N, other=0)
        logits = tl.dot(q, k) * SCALE
        logits = tl.where(keys[None, :] < N, logits, -float("inf"))
        new_m = tl.maximum(m, tl.max(logits, axis=1))
        probs = tl.exp2(logits - new_m[:, None])
        alpha = tl.exp2(m - new_m)
        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(V + keys[:, None] * VN + h * VH + ds[None, :] * VD, keys[:, None] < N, other=0)
        acc = tl.dot(probs.to(v.dtype), v, acc)
        m = new_m
    out = acc / normalizer[:, None]
    tl.store(output + rows[:, None] * H * D + h * D + ds[None, :], out, rows[:, None] < N)


def attend_blocks(q, k, v, routes, block=64):
    _, n, h, d = q.shape
    nb = triton.cdiv(n, block)
    assert routes.shape[:2] == (h, nb) and routes.dtype == torch.int32 and routes.is_contiguous()
    out = torch.empty(q.shape, device=q.device, dtype=v.dtype)
    _forward[(nb, h)](
        q,
        k,
        v,
        routes,
        out,
        n,
        h,
        d,
        *q.stride()[1:],
        *k.stride()[1:],
        *v.stride()[1:],
        block,
        nb,
        routes.shape[-1],
        d**-0.5 * 1.4426950408889634,
        num_warps=4 if block == 64 else 8,
        num_stages=2,
    )
    return out
