"""Per-patient preprocessing: DICOM -> compact npz used by training/evaluation.

npz contents
  img      int16 (Z, S, S)  HU, resized to S x S with INTER_AREA
  mask     uint8 (Z, S, S)  lung mask, resized with INTER_NEAREST (training target)
  mask_full uint8 (Z, H, W) lung mask at original resolution (evaluation reference)
  positions float (Z,)      slice positions (mm)
  pixel_spacing, slice_spacing
  window_mm float (4,)      only with spacing normalization (extension E4): the model grid's extent
                            (top, bottom, left, right) in mm from the original image's top-left corner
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


def _crop_pad(vol: np.ndarray, axis: int, offset: int, canvas: int, value) -> np.ndarray:
    """Take `canvas` pixels along `axis` starting at `offset` (negative offset = pad before)."""
    n = vol.shape[axis]
    before, after = max(-offset, 0), max(offset + canvas - n, 0)
    if before or after:
        pad = [(0, 0)] * vol.ndim
        pad[axis] = (before, after)
        vol = np.pad(vol, pad, constant_values=value)
    start = max(offset, 0)
    return np.take(vol, np.arange(start, start + canvas), axis=axis)


def normalize_spacing(vol: np.ndarray, pixel_spacing, target_mm: float, canvas: int, pad_value,
                      is_mask: bool) -> tuple[np.ndarray, np.ndarray]:
    """Resample (Z, H, W) to `target_mm` per pixel, then centre crop/pad each axis to `canvas`.

    Returns the volume and window_mm = (top, bottom, left, right): the canvas extent in mm from the
    original top-left image corner, used to map predictions back to the original grid. When the
    spacing already equals the target the volume is returned unchanged (byte-identical)."""
    h, w = vol.shape[1:]
    ny, nx = round(h * float(pixel_spacing[0]) / target_mm), round(w * float(pixel_spacing[1]) / target_mm)
    if (ny, nx) != (h, w):
        interp = cv2.INTER_LINEAR if ny * nx > h * w else cv2.INTER_AREA
        if is_mask:  # linear + threshold 0.5: centre-aligned, unlike OpenCV's nearest (half-pixel offset)
            vol = np.stack([cv2.resize(s.astype(np.float32), (nx, ny), interpolation=interp) >= 0.5
                            for s in vol]).astype(np.uint8)
        else:
            vol = np.stack([cv2.resize(s, (nx, ny), interpolation=interp) for s in vol])
    step_y, step_x = h * float(pixel_spacing[0]) / ny, w * float(pixel_spacing[1]) / nx  # exact after rounding
    off_y, off_x = (ny - canvas) // 2, (nx - canvas) // 2
    vol = _crop_pad(_crop_pad(vol, 1, off_y, canvas, pad_value), 2, off_x, canvas, pad_value)
    window = np.array([off_y * step_y, (off_y + canvas) * step_y, off_x * step_x, (off_x + canvas) * step_x])
    return vol, window


def lung_outside_window(mask_full: np.ndarray, pixel_spacing, window_mm) -> float:
    """Fraction of reference lung voxels whose pixel centres fall outside the model grid (lost by cropping)."""
    h, w = mask_full.shape[1:]
    y = (np.arange(h) + 0.5) * float(pixel_spacing[0])
    x = (np.arange(w) + 0.5) * float(pixel_spacing[1])
    inside = ((y >= window_mm[0]) & (y <= window_mm[1]))[:, None] & ((x >= window_mm[2]) & (x <= window_mm[3]))[None]
    return float(1.0 - mask_full[:, inside].sum() / mask_full.sum())


def process_patient(patient_dir: Path, out_dir: Path, size: int, lung_rois: list[str],
                    spacing: dict | None = None) -> dict:
    """`spacing` (extension E4) = {target_spacing_mm, canvas_size, pad_hu}; None = plain resize."""
    files = find_patient_files(patient_dir)
    ct = load_ct_volume(files.ct_files)
    if len(ct.datasets) != len(files.ct_files):
        raise AssertionError("Slice count != CT file count")

    mask_full = lung_mask(ct, files.rtstruct_file, lung_rois)
    if mask_full.sum() == 0:
        raise AssertionError(f"{files.patient_id}: empty lung mask")

    hu, mask_model, extra, geometry = ct.hu, mask_full, {}, {}
    if spacing is not None:
        args = (ct.pixel_spacing, spacing["target_spacing_mm"], spacing["canvas_size"])
        hu, window = normalize_spacing(hu, *args, pad_value=spacing["pad_hu"], is_mask=False)
        mask_model, window_m = normalize_spacing(mask_full, *args, pad_value=0, is_mask=True)
        assert np.array_equal(window, window_m)
        extra = {"window_mm": window}
        geometry = {"window_mm": [round(float(v), 2) for v in window],
                    "lung_outside_window_fraction": lung_outside_window(mask_full, ct.pixel_spacing, window)}

    img = np.round(resize_image(hu, size)).astype(np.int16)
    mask = resize_mask(mask_model, size)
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
        **extra,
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
        **geometry,
    }
