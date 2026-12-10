"""Segmentation metrics."""
from __future__ import annotations

import numpy as np


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Volumetric Dice over all voxels. Both empty -> 1.0 (perfect agreement)."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {ref.shape}")
    denom = pred.sum() + ref.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, ref).sum() / denom)
