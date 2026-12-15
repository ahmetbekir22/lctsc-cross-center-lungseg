"""Tests for patient-level splits and the augmentation switch."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from lctsc.config import load_config
from lctsc.data import IntensityAug, SliceDataset, normalize
from lctsc.splits import make_splits, validate_splits

PIDS = [f"LCTSC-Train-S{c}-{i:03d}" for c in (1, 2, 3) for i in range(1, 13)]


@pytest.fixture
def cfg():
    return load_config()


def test_splits_patient_level_and_s3_isolated(cfg):
    df = make_splits(PIDS, cfg)
    assert not df.patient_id.duplicated().any()
    assert set(df[df.center == "S3"].split) == {"external_test"}
    assert (df.split == "external_test").sum() == 12
    counts = df[df.center != "S3"].groupby(["center", "split"]).size()
    for c in ("S1", "S2"):
        assert (counts[c]["train"], counts[c]["val"], counts[c]["test"]) == (8, 2, 2)


def test_splits_deterministic(cfg):
    pd.testing.assert_frame_equal(make_splits(PIDS, cfg), make_splits(PIDS, cfg))


def test_validate_rejects_leak(cfg):
    df = make_splits(PIDS, cfg)
    df.loc[df.center == "S3", "split"] = "train"
    with pytest.raises(AssertionError):
        validate_splits(df, cfg)


def test_normalize_range():
    x = normalize(torch.tensor([-3024.0, -1000.0, -300.0, 400.0, 3000.0]), (-1000, 400))
    assert torch.allclose(x, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]))


def test_aug_only_when_given(tmp_path):
    img = np.full((4, 8, 8), -500, np.int16)
    np.savez(tmp_path / "P.npz", img=img, mask=np.zeros((4, 8, 8), np.uint8))
    plain = SliceDataset(tmp_path, ["P"], (-1000, 400))
    torch.manual_seed(0)
    xs = torch.stack([plain[i % 4][0] for i in range(40)])
    assert torch.all(xs == xs[0])                          # no aug -> deterministic input

    aug = SliceDataset(tmp_path, ["P"], (-1000, 400), aug=IntensityAug(1.0, (0.9, 1.1), (-50, 50)))
    xa = torch.stack([aug[i % 4][0] for i in range(40)])
    assert xa.unique().numel() > 1                         # aug -> varying input
    hu = xa * 1400 - 1000                                  # back to HU; bounds of s,b
    assert hu.min() >= -500 * 1.1 - 50 - 1e-3 and hu.max() <= -500 * 0.9 + 50 + 1e-3


def test_context_index_clamps_at_volume_ends():
    from lctsc.data import context_index
    idx = context_index(4, 1)
    assert idx.tolist() == [[0, 0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 3]]
    assert context_index(3, 0).tolist() == [[0], [1], [2]]


def test_slice_dataset_context_never_crosses_patients(tmp_path):
    import numpy as np
    from lctsc.data import SliceDataset
    for pid, z, val in [("P1", 3, 100), ("P2", 2, 200)]:
        img = (np.arange(z)[:, None, None] + val).astype(np.int16) * np.ones((1, 4, 4), np.int16)
        np.savez(tmp_path / f"{pid}.npz", img=img, mask=np.zeros((z, 4, 4), np.uint8))
    clip = (0, 1000)
    flat = SliceDataset(tmp_path, ["P1", "P2"], clip)
    ds = SliceDataset(tmp_path, ["P1", "P2"], clip, context_slices=1)
    assert len(ds) == 5 and flat[0][0].shape == (1, 4, 4) and ds[0][0].shape == (3, 4, 4)
    hu = lambda x: (x[:, 0, 0] * 1000).round().int().tolist()  # noqa: E731
    assert hu(ds[2][0]) == [101, 102, 102]   # last slice of P1: upper neighbour clamped, not P2
    assert hu(ds[3][0]) == [200, 200, 201]   # first slice of P2
    assert torch.equal(flat[1][0][0], ds[1][0][1])  # centre channel == 2D input
