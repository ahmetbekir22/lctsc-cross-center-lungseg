"""DICOM reading: locate the CT series and RTSTRUCT of a patient, build a sorted HU volume.

Series are identified by the DICOM Modality tag, never by folder name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset


@dataclass
class PatientFiles:
    patient_id: str
    ct_files: list[Path]
    rtstruct_file: Path


@dataclass
class CTVolume:
    hu: np.ndarray                 # (Z, H, W) float32, Hounsfield units, sorted along slice normal
    positions: np.ndarray          # (Z,) slice position along the slice normal (mm), ascending
    pixel_spacing: tuple[float, float]  # (row, col) mm
    slice_spacing: float           # mm, from positions
    datasets: list[Dataset]        # sorted, pixel data included (needed by rt-utils)
    meta: dict = field(default_factory=dict)


def find_patient_files(patient_dir: Path) -> PatientFiles:
    """Group a patient's .dcm files by Modality. Requires exactly one CT series and one RTSTRUCT."""
    ct_by_series: dict[str, list[Path]] = {}
    rtstructs: list[Path] = []
    for f in sorted(patient_dir.rglob("*.dcm")):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        if ds.Modality == "CT":
            ct_by_series.setdefault(ds.SeriesInstanceUID, []).append(f)
        elif ds.Modality == "RTSTRUCT":
            rtstructs.append(f)
    if len(ct_by_series) != 1 or len(rtstructs) != 1:
        raise ValueError(
            f"{patient_dir.name}: expected 1 CT series and 1 RTSTRUCT, "
            f"found {len(ct_by_series)} CT series and {len(rtstructs)} RTSTRUCT"
        )
    (ct_files,) = ct_by_series.values()
    return PatientFiles(patient_dir.name, ct_files, rtstructs[0])


def slice_normal(ds: Dataset) -> np.ndarray:
    iop = np.asarray(ds.ImageOrientationPatient, dtype=float)
    return np.cross(iop[:3], iop[3:])


def load_ct_volume(ct_files: list[Path], spacing_tol: float = 0.01) -> CTVolume:
    """Read CT slices, sort them by position along the slice normal and convert to HU."""
    datasets = [pydicom.dcmread(f) for f in ct_files]
    normal = slice_normal(datasets[0])
    for ds in datasets[1:]:
        if not np.allclose(slice_normal(ds), normal, atol=1e-4):
            raise ValueError("Slices have different orientations")

    positions = np.array([np.dot(normal, np.asarray(ds.ImagePositionPatient, float)) for ds in datasets])
    order = np.argsort(positions)
    datasets = [datasets[i] for i in order]
    positions = positions[order]

    gaps = np.diff(positions)
    if len(gaps) == 0 or gaps.min() <= 0:
        raise ValueError("Duplicate or missing slice positions")
    if gaps.max() - gaps.min() > spacing_tol:
        raise ValueError(f"Non-uniform slice spacing: min {gaps.min():.3f}, max {gaps.max():.3f} mm")

    hu = np.stack([to_hu(ds) for ds in datasets]).astype(np.float32)
    ps = tuple(float(v) for v in datasets[0].PixelSpacing)

    first = datasets[0]
    meta = {
        "manufacturer": str(getattr(first, "Manufacturer", "") or ""),
        "model": str(getattr(first, "ManufacturerModelName", "") or ""),
        "kvp": _float_or_nan(getattr(first, "KVP", None)),
        "kernel": str(getattr(first, "ConvolutionKernel", "") or ""),
        "slice_thickness": _float_or_nan(getattr(first, "SliceThickness", None)),
        "contrast_agent": str(getattr(first, "ContrastBolusAgent", "") or ""),
        "series_description": str(getattr(first, "SeriesDescription", "") or ""),
        "study_description": str(getattr(first, "StudyDescription", "") or ""),
        "rescale_intercept": float(first.RescaleIntercept),
        "rescale_slope": float(first.RescaleSlope),
        "series_uid": str(first.SeriesInstanceUID),
    }
    return CTVolume(hu, positions, ps, float(gaps.mean()), datasets, meta)


def to_hu(ds: Dataset) -> np.ndarray:
    """Raw stored values -> Hounsfield units using this slice's own slope/intercept."""
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return ds.pixel_array.astype(np.float32) * slope + intercept


def _float_or_nan(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")
