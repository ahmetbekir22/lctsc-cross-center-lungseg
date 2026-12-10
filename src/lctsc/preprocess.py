"""Per-patient preprocessing: DICOM -> compact npz used by training/evaluation.

npz contents
  img      int16 (Z, S, S)  HU, resized to S x S with INTER_AREA
  mask     uint8 (Z, S, S)  lung mask, resized with INTER_NEAREST (training target)
  mask_full uint8 (Z, H, W) lung mask at original resolution (evaluation reference)
  positions float (Z,)      slice positions (mm)
  pixel_spacing, slice_spacing
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import center_of
from .dicom_io import find_patient_files, load_ct_volume
from .masks import lung_mask

PADDING_HU = -1500  # values below this are scanner padding (e.g. -3024 outside FOV), not tissue


def resize_image(vol: np.ndarray, size: int) -> np.ndarray:
    return np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_AREA) for s in vol])


def resize_mask(vol: np.ndarray, size: int) -> np.ndarray:
    return np.stack([cv2.resize(s, (size, size), interpolation=cv2.INTER_NEAREST) for s in vol])


def process_patient(patient_dir: Path, out_dir: Path, size: int, lung_rois: list[str]) -> dict:
    files = find_patient_files(patient_dir)
    ct = load_ct_volume(files.ct_files)
    if len(ct.datasets) != len(files.ct_files):
        raise AssertionError("Slice count != CT file count")

    mask_full = lung_mask(ct, files.rtstruct_file, lung_rois)
    if mask_full.sum() == 0:
        raise AssertionError(f"{files.patient_id}: empty lung mask")

    img = np.round(resize_image(ct.hu, size)).astype(np.int16)
    mask = resize_mask(mask_full, size)
    assert img.shape == mask.shape and set(np.unique(mask)) <= {0, 1}

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{files.patient_id}.npz",
        img=img,
        mask=mask,
        mask_full=mask_full,
        positions=ct.positions,
        pixel_spacing=np.array(ct.pixel_spacing),
        slice_spacing=np.array(ct.slice_spacing),
    )

    lung_hu = ct.hu[mask_full.astype(bool)]
    lung_slices = np.flatnonzero(mask_full.any(axis=(1, 2)))
    voxel_ml = ct.pixel_spacing[0] * ct.pixel_spacing[1] * ct.slice_spacing / 1000.0
    return {
        "patient_id": files.patient_id,
        "center": center_of(files.patient_id),
        "n_slices": ct.hu.shape[0],
        "rows": ct.hu.shape[1],
        "cols": ct.hu.shape[2],
        "pixel_spacing_mm": ct.pixel_spacing[0],
        "slice_spacing_mm": round(ct.slice_spacing, 3),
        "z_extent_mm": round(float(ct.positions[-1] - ct.positions[0]), 1),
        **{k: v for k, v in ct.meta.items() if k != "series_uid"},
        "hu_min": float(ct.hu.min()),
        "hu_max": float(ct.hu.max()),
        "padding_fraction": float((ct.hu < PADDING_HU).mean()),
        "lung_volume_ml": round(float(mask_full.sum() * voxel_ml), 1),
        "lung_slice_first": int(lung_slices[0]),
        "lung_slice_last": int(lung_slices[-1]),
        "lung_slice_fraction": round(len(lung_slices) / ct.hu.shape[0], 3),
        "lung_hu_p5": float(np.percentile(lung_hu, 5)),
        "lung_hu_median": float(np.median(lung_hu)),
        "lung_hu_p95": float(np.percentile(lung_hu, 95)),
    }
