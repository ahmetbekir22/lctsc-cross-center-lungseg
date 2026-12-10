"""Fast correctness tests for the data pipeline (synthetic data, no patient files needed)."""
from __future__ import annotations

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from lctsc.config import center_of
from lctsc.dicom_io import load_ct_volume, to_hu
from lctsc.metrics import dice
from lctsc.preprocess import resize_mask

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"


def make_ct_slice(path, z: float, value: int, intercept: float = -1024.0, slope: float = 1.0, size: int = 8):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CT_STORAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = CT_STORAGE, meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.SeriesInstanceUID = "1.2.3"
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.PixelSpacing = [0.5, 0.5]
    ds.Rows = ds.Columns = size
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleIntercept, ds.RescaleSlope = intercept, slope
    ds.PixelData = np.full((size, size), value, dtype=np.int16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def test_dice_edge_cases():
    a = np.zeros((2, 4, 4), bool)
    assert dice(a, a) == 1.0                       # both empty
    b = a.copy(); b[0, :2] = True
    assert dice(b, b) == 1.0                       # identical
    assert dice(b, a) == 0.0                       # one empty
    c = a.copy(); c[0, 1:3] = True                 # half overlap: 2*4/(8+8)
    assert dice(b, c) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        dice(a, np.zeros((1, 4, 4)))


def test_to_hu_uses_slope_and_intercept(tmp_path):
    ds = pydicom.dcmread(make_ct_slice(tmp_path / "a.dcm", 0.0, 100, intercept=-1000, slope=2.0))
    assert np.all(to_hu(ds) == 100 * 2.0 - 1000)


def test_slices_sorted_by_position_not_filename(tmp_path):
    zs = [10.0, 0.0, 5.0, 2.5, 7.5]                 # shuffled positions; value encodes z
    files = [make_ct_slice(tmp_path / f"{i}.dcm", z, int(z * 10)) for i, z in enumerate(zs)]
    ct = load_ct_volume(files)
    assert np.allclose(ct.positions, sorted(zs))
    assert np.allclose(ct.hu[:, 0, 0], np.array(sorted(zs)) * 10 - 1024)
    assert ct.slice_spacing == pytest.approx(2.5)


def test_nonuniform_spacing_raises(tmp_path):
    files = [make_ct_slice(tmp_path / f"{i}.dcm", z, 0) for i, z in enumerate([0.0, 2.5, 7.5])]
    with pytest.raises(ValueError, match="Non-uniform"):
        load_ct_volume(files)


def test_resized_mask_stays_binary():
    rng = np.random.default_rng(0)
    m = (rng.random((3, 64, 64)) > 0.5).astype(np.uint8)
    r = resize_mask(m, 32)
    assert r.shape == (3, 32, 32) and set(np.unique(r)) <= {0, 1}


def test_center_of():
    assert center_of("LCTSC-Train-S3-012") == "S3"
    with pytest.raises(ValueError):
        center_of("LCTSC-Train-X9-001")
