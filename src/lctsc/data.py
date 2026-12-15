"""In-memory slice dataset, HU normalization and intensity augmentation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_patient(processed_dir: Path, pid: str) -> dict[str, np.ndarray]:
    with np.load(processed_dir / f"{pid}.npz") as d:
        return {k: d[k] for k in d.files}


def normalize(hu: torch.Tensor, hu_clip: tuple[float, float]) -> torch.Tensor:
    """Clip HU to the window and scale to [0, 1]. Identical for both models."""
    lo, hi = hu_clip
    return (hu.clamp(lo, hi) - lo) / (hi - lo)


def context_index(n_slices: int, context_slices: int) -> np.ndarray:
    """(n_slices, 2k+1) slice indices [z-k .. z+k] per slice, clamped at the volume ends.
    k = 0 gives single-slice (2D) input; k > 0 gives 2.5D input with neighbours as channels.
    Slices are stored sorted by position, so neighbours in the array are neighbours in space."""
    if context_slices < 0:
        raise ValueError("context_slices must be >= 0")
    offsets = np.arange(-context_slices, context_slices + 1)
    return np.clip(np.arange(n_slices)[:, None] + offsets[None, :], 0, n_slices - 1)


class IntensityAug:
    """HU' = HU * s + b with probability p (applied in HU, before clipping)."""

    def __init__(self, prob: float, scale: tuple[float, float], shift_hu: tuple[float, float]):
        self.prob, self.scale, self.shift = prob, scale, shift_hu

    def __call__(self, hu: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.prob:
            return hu
        s = self.scale[0] + (self.scale[1] - self.scale[0]) * torch.rand(())
        b = self.shift[0] + (self.shift[1] - self.shift[0]) * torch.rand(())
        return hu * s + b


class SliceDataset(Dataset):
    """All axial slices (with or without lung) of the given patients, held in RAM.

    `aug` must only be passed for the training set.
    """

    def __init__(self, processed_dir: Path, patient_ids: list[str], hu_clip, aug: IntensityAug | None = None,
                 context_slices: int = 0):
        if not patient_ids:
            raise ValueError("No patients given")
        imgs, masks, ctx, start = [], [], [], 0
        for pid in patient_ids:
            d = load_patient(processed_dir, pid)
            imgs.append(d["img"])
            masks.append(d["mask"])
            ctx.append(context_index(len(d["img"]), context_slices) + start)  # never crosses patients
            start += len(d["img"])
        self.img = torch.from_numpy(np.concatenate(imgs))      # int16 HU
        self.mask = torch.from_numpy(np.concatenate(masks))    # uint8
        self.ctx = torch.from_numpy(np.concatenate(ctx))       # (N, 2k+1) input slices per target slice
        self.hu_clip = tuple(hu_clip)
        self.aug = aug
        self.patient_ids = list(patient_ids)

    def __len__(self) -> int:
        return len(self.img)

    def __getitem__(self, i: int):
        hu = self.img[self.ctx[i]].float()                    # (2k+1, H, W); one aug draw for all channels
        if self.aug is not None:
            hu = self.aug(hu)
        x = normalize(hu, self.hu_clip)
        y = self.mask[i].float().unsqueeze(0)
        return x, y
