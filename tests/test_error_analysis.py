"""Synthetic checks for the E2 error-analysis metrics (known answers, no data needed)."""
import numpy as np
import pandas as pd
import pytest

from lctsc.config import load_config
from lctsc.error_analysis import (dense_fn_share, hu_bin_counts, hu_bin_labels, seed_mean_long,
                                  surface_distances, z_region_metrics)

EDGES = [-900, -700, -500]


def test_bin_labels():
    assert hu_bin_labels(EDGES) == ["<-900", "-900..-700", "-700..-500", ">=-500"]


def test_hu_bin_counts_known_voxels():
    hu = np.array([[[-950, -800, -600, -100, -700]]], dtype=float)  # -700 falls in -700..-500
    ref = np.array([[[1, 1, 1, 1, 0]]])
    pred = np.array([[[1, 0, 1, 0, 1]]])
    b = hu_bin_counts(pred, ref, hu, EDGES).set_index("hu_bin")
    assert b.ref_vox.tolist() == [1, 1, 1, 1]
    assert b.fn.tolist() == [0, 1, 0, 1]
    assert b.fp.tolist() == [0, 0, 1, 0]
    assert b.tp.tolist() == [1, 0, 1, 0]
    assert (b.tp + b.fn == b.ref_vox).all() and (b.tp + b.fp == b.pred_vox).all()
    assert dense_fn_share(b.reset_index(), EDGES, -700) == pytest.approx(0.5)


def test_dense_share_needs_an_edge_and_handles_no_fn():
    b = hu_bin_counts(np.ones((1, 1, 2)), np.ones((1, 1, 2)), np.full((1, 1, 2), -800.0), EDGES)
    assert np.isnan(dense_fn_share(b, EDGES, -700))
    with pytest.raises(ValueError):
        dense_fn_share(b, EDGES, -650)


def test_hu_bins_shape_mismatch():
    with pytest.raises(ValueError):
        hu_bin_counts(np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), np.zeros((1, 2, 3)), EDGES)


def test_surface_distance_single_voxels_anisotropic():
    a = np.zeros((5, 4, 6), bool)
    b = np.zeros_like(a)
    a[2, 1, 1] = True
    b[2, 1, 4] = True                     # 3 columns apart, column spacing 0.5 mm -> 1.5 mm
    assert surface_distances(a, b, (2.5, 0.7, 0.5)) == pytest.approx((1.5, 1.5))
    b2 = np.zeros_like(a)
    b2[4, 1, 1] = True                    # 2 slices apart, slice spacing 2.5 mm -> 5 mm
    assert surface_distances(a, b2, (2.5, 0.7, 0.5)) == pytest.approx((5.0, 5.0))


def test_surface_distance_identical_empty_and_one_empty():
    m = np.zeros((6, 8, 8), bool)
    m[1:5, 2:6, 2:6] = True
    assert surface_distances(m, m, (1, 1, 1)) == (0.0, 0.0)
    assert surface_distances(np.zeros_like(m), np.zeros_like(m), (1, 1, 1)) == (0.0, 0.0)
    assert all(np.isnan(surface_distances(m, np.zeros_like(m), (1, 1, 1))))


def test_surface_distance_shifted_box_bounded_by_shift():
    ref = np.zeros((10, 20, 20), bool)
    ref[2:8, 5:15, 5:15] = True
    pred = np.roll(ref, 2, axis=2)         # 2 columns at 0.8 mm
    hd, assd = surface_distances(pred, ref, (3.0, 0.8, 0.8))
    assert 0 < assd < hd <= 1.6 + 1e-9


def test_surface_distance_crop_matches_full():
    ref = np.zeros((12, 30, 30), bool)
    ref[3:9, 8:20, 6:22] = True
    pred = ref.copy()
    pred[4:6, 18:24, 10:14] = True
    pred[7, 9:12, 9:12] = False
    full = np.pad(ref, 5), np.pad(pred, 5)  # padding must not change anything
    sp = (2.0, 0.9, 1.1)
    assert surface_distances(pred, ref, sp) == pytest.approx(surface_distances(full[1], full[0], sp))


def test_z_regions_split_lung_extent_into_thirds():
    z = 12
    positions = np.arange(z) * 2.5 + 100.0      # ascending = inferior -> superior
    ref = np.zeros((z, 4, 4), np.uint8)
    ref[3:12, 1:3, 1:3] = 1                      # lung on slices 3..11 -> thirds of 3 slices
    pred = ref.copy()
    pred[9:12] = 0                               # apex fully missed
    pred[0, 0, 0] = 1                            # false positive below the lung
    r = z_region_metrics(pred, ref, positions, ["base", "middle", "apex"]).set_index("region")
    assert r.n_slices.tolist() == [3, 3, 3, 3]
    assert r.loc["base", "dice"] == 1.0 and r.loc["middle", "dice"] == 1.0
    assert r.loc["apex", "dice"] == 0.0 and r.loc["apex", "fn"] == 12
    assert r.loc["outside", "fp"] == 1 and r.loc["outside", "ref_vox"] == 0


def test_z_regions_follow_positions_not_array_order():
    positions = np.array([10.0, 7.5, 5.0, 2.5, 0.0])   # descending storage order
    ref = np.ones((5, 2, 2), np.uint8)
    pred = ref.copy()
    pred[0] = 0                                         # highest position = apex
    r = z_region_metrics(pred, ref, positions, ["base", "middle", "apex"]).set_index("region")
    assert r.loc["apex", "fn"] == 4 and r.loc["base", "fn"] == 0


def test_seed_mean_long_averages_seeds():
    key = {"model": "A_baseline", "eval_set": "external_S3", "patient_id": "P"}
    surface = pd.DataFrame([{**key, "seed": s, "dice": d, "hd_mm": 1.0, "assd_mm": 0.5, "fn_dense_share": 0.2}
                            for s, d in [(0, 0.96), (1, 0.98)]])
    hu = pd.DataFrame([{**key, "seed": s, "hu_bin": "<-900", "ref_vox": 10, "fn": f} for s, f in [(0, 1), (1, 3)]])
    reg = pd.DataFrame([{**key, "seed": s, "region": rg, "dice": 0.9, "slice_dice_mean": 0.8, "fp": 4}
                        for s in (0, 1) for rg in ("apex", "outside")])
    long = seed_mean_long(surface, hu, reg).set_index("metric").value
    assert long["dice"] == pytest.approx(0.97)
    assert long["fn_rate_<-900"] == pytest.approx(0.2)
    assert long["dice_apex"] == pytest.approx(0.9) and long["fp_vox_outside"] == 4


def test_config_has_error_analysis_settings():
    ea = load_config()["error_analysis"]
    assert ea["dense_from_hu"] in ea["hu_bin_edges"]
    assert ea["hu_bin_edges"] == sorted(ea["hu_bin_edges"])
    assert len(ea["z_regions"]) == 3
