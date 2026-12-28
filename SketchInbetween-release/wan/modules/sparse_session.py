# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Request-scoped routing with explicit sampler step and CFG branch accounting."""

import torch

from .routed_sparse import sparse_attention


class SparseSession:
    def __init__(
        self, model, ratio, steps, sparse_fn=None, trajectory_prior=None, trajectory_stats=None
    ):
        if ratio not in (None, 0.25, 0.35, 0.4, 0.5):
            raise ValueError("Only dense or optional 25%/35%/40%/50% is supported")
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("Invalid sampler step count")
        self.attentions = [b.self_attn for b in model.blocks]
        self.ratio, self.steps = ratio, steps
        self.fn = sparse_fn or sparse_attention
        self.forward_index = -1
        self.seen = set()
        self.calls = 0
        self.signature = None
        self.trajectory_prior = trajectory_prior
        self.trajectory_stats = trajectory_stats
        if trajectory_prior is not None:
            import math

            if (
                ratio is None
                or trajectory_prior.shape != (317, 317)
                or trajectory_prior.dtype != torch.bool
            ):
                raise ValueError("Trajectory prior requires sparse 13x30x52 token layout")
            if trajectory_prior.diagonal().any() or int(
                trajectory_prior.sum(-1).max()
            ) >= math.ceil(317 * ratio):
                raise ValueError("Trajectory prior exceeds budget or includes diagonal")
            if trajectory_stats is None:
                raise ValueError("Trajectory routing statistics required")

    def __enter__(self):
        if self.ratio is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("Sparse attention requires inference mode")
            if any(getattr(a, "_sparse_session", None) is not None for a in self.attentions):
                raise RuntimeError("Nested/concurrent sparse request is unsupported")
            for i, a in enumerate(self.attentions):
                a._sparse_session, a._sparse_layer = self, i
        return self

    def begin_forward(self, step, branch):
        if self.forward_index >= 0 and self.ratio is not None:
            if len(self.seen) != len(self.attentions):
                raise RuntimeError("Missing attention layer in previous CFG forward")
        index = step * 2 + {"cond": 0, "uncond": 1}[branch]
        if index != self.forward_index + 1 or not 0 <= step < self.steps:
            raise RuntimeError("Unexpected sampler step/CFG branch order")
        self.forward_index = index
        self.seen = set()

    def attend(self, layer, q, k, v, lengths, grid, window):
        if self.forward_index < 0 or layer in self.seen or not 0 <= layer < len(self.attentions):
            raise RuntimeError("Attention called outside its unique forward context")
        if tuple(window) != (-1, -1):
            raise ValueError("Local window attention is not supported by this sparse kernel")
        signature = (
            tuple(q.shape),
            tuple(k.shape),
            tuple(v.shape),
            q.device,
            q.dtype,
            k.dtype,
            v.dtype,
        )
        if signature != self.signature:
            if q.shape != (1, 20280, 40, 128) or k.shape != q.shape or v.shape != q.shape:
                raise ValueError("Sparse routing supports only 49 latent-input frames at 480x832")
            if lengths.tolist() != [20280] or grid.tolist() != [[13, 30, 52]]:
                raise ValueError("Padded or unsupported token layout")
            self.signature = signature
        self.seen.add(layer)
        self.calls += 1
        kwargs = dict(keep_ratio=self.ratio, block=64)
        if self.trajectory_prior is not None:
            if self.trajectory_prior.device != q.device:
                self.trajectory_prior = self.trajectory_prior.to(q.device)
            kwargs["trajectory_prior"] = self.trajectory_prior
        return self.fn(q, k, v, **kwargs)

    def stats(self):
        result = dict(
            keep_ratio=self.ratio,
            sampler_steps=self.steps,
            dit_forwards=self.forward_index + 1,
            sparse_calls=self.calls,
            layers=len(self.attentions),
        )
        if self.trajectory_stats is not None:
            result["trajectory_routing"] = dict(self.trajectory_stats)
        return result

    def __exit__(self, exc_type, exc, tb):
        if self.ratio is not None:
            for a in self.attentions:
                if getattr(a, "_sparse_session", None) is self:
                    del a._sparse_session
                    del a._sparse_layer
        if exc_type is None:
            if self.forward_index + 1 != self.steps * 2:
                raise RuntimeError("Incomplete CFG sampling sequence")
            if self.ratio is not None and (
                len(self.seen) != len(self.attentions)
                or self.calls != self.steps * 2 * len(self.attentions)
            ):
                raise RuntimeError("Incomplete sparse attention coverage")
        return False
