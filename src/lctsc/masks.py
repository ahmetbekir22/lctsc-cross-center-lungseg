"""RTSTRUCT contours -> voxel masks aligned with our sorted CT volume (via rt-utils)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from rt_utils import RTStructBuilder

from .dicom_io import CTVolume


def roi_masks(ct: CTVolume, rtstruct_file: Path, roi_names: list[str]) -> dict[str, np.ndarray]:
    """Rasterize the named ROIs. Returns {name: bool array (Z, H, W)} in `ct` slice order.

    ROIs are matched by exact name; a missing ROI raises. rt-utils returns masks as
    (rows, cols, slices) in its own slice order, so slices are re-mapped by SOPInstanceUID
    instead of assuming both orders agree.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rt = RTStructBuilder.create_from(dicom_series_path=list(ct.datasets), rt_struct_path=str(rtstruct_file))

    available = rt.get_roi_names()
    missing = [n for n in roi_names if n not in available]
    if missing:
        raise KeyError(f"ROIs {missing} not in RTSTRUCT (available: {available})")

    rt_index = {str(ds.SOPInstanceUID): i for i, ds in enumerate(rt.series_data)}
    idx = np.array([rt_index[str(ds.SOPInstanceUID)] for ds in ct.datasets])

    out = {}
    for name in roi_names:
        m = rt.get_roi_mask_by_name(name)            # (H, W, Z_rt)
        out[name] = np.moveaxis(m, -1, 0)[idx].astype(bool)
    return out


def lung_mask(ct: CTVolume, rtstruct_file: Path, lung_rois: list[str]) -> np.ndarray:
    """Union of the lung ROIs as a single binary class, uint8 (Z, H, W)."""
    masks = roi_masks(ct, rtstruct_file, lung_rois)
    union = np.zeros(ct.hu.shape, dtype=bool)
    for m in masks.values():
        union |= m
    return union.astype(np.uint8)
