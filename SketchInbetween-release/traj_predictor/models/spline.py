# Adapted for standalone SketchInbetween inference. See NOTICE.
"""Temporal basis functions for motion curves."""

from __future__ import annotations

import numpy as np


def sin_basis(s, n_mode: int = 8) -> np.ndarray:
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    k = np.arange(1, n_mode + 1, dtype=np.float64)
    return np.sin(np.pi * s[:, None] * k[None, :])
