"""Synthetic checks for E8 (stress test) and E9 (HU calibration) helpers."""
import numpy as np
import pandas as pd
import pytest

from lctsc.config import load_config
from lctsc.hu_calibration import air_outside_body, body_mask, fat_peak, per_center
from lctsc.stress_test import add_drop, apply_shift, conditions, h12_table, in_training_range

AUG = {"scale": [0.9, 1.1], "shift_hu": [-50, 50]}


def test_conditions_reference_first_and_grid_from_config():
    st = load_config()["stress_test"]
    c = conditions(st)
    assert c[0] == ("reference", 1.0, 0.0)
    assert len(c) == 1 + len(st["shifts_hu"]) + len(st["scales"])
    assert 0 not in st["shifts_hu"] and 1.0 not in st["scales"]  # reference is not duplicated


def test_apply_shift_is_the_augmentation_transform():
    img = np.array([[[-1000, 0, 400]]], np.int16)
    assert apply_shift(img, 1.1, -50).ravel().tolist() == pytest.approx([-1150.0, -50.0, 390.0])


def test_training_range_edges_inclusive():
    assert in_training_range(1.1, 0, AUG) and in_training_range(1.0, -50, AUG)
    assert not in_training_range(1.15, 0, AUG) and not in_training_range(1.0, 100, AUG)


def test_add_drop_and_h12():
    rows = []
    for m, run, drop_out in [("A_baseline", "A_s0", -0.03), ("B_intensity", "B_s0", -0.01)]:
        rows += [{"model": m, "run": run, "eval_set": "x", "patient_id": "P", "kind": "reference",
                  "s": 1.0, "b": 0.0, "in_range": True, "dice": 0.97},
                 {"model": m, "run": run, "eval_set": "x", "patient_id": "P", "kind": "shift",
                  "s": 1.0, "b": 50.0, "in_range": True, "dice": 0.968},
                 {"model": m, "run": run, "eval_set": "x", "patient_id": "P", "kind": "shift",
                  "s": 1.0, "b": 200.0, "in_range": False, "dice": 0.97 + drop_out}]
    df = add_drop(pd.DataFrame(rows))
    assert df[df.kind == "reference"].dice_drop.abs().max() == 0
    h = h12_table(df, 0.005).set_index("in_training_range")
    assert h.loc[False, "mean_drop_A"] == pytest.approx(-0.03)
    assert h.loc[False, "B_minus_A"] == pytest.approx(0.02)
    assert bool(h.loc[True, "A_within_margin"]) and not bool(h.loc[False, "A_within_margin"])


def _phantom():
    hu = np.full((4, 40, 40), -1000.0)
    hu[:, :2, :] = -3024                      # padding outside the field of view
    hu[:, 8:32, 8:32] = -100                  # fat
    hu[:, 12:28, 12:28] = 40                  # soft tissue
    hu[:, 16:24, 16:24] = -850                # lung, a hole inside the body
    hu[:, 36:38, 5:35] = 200                  # couch, separate and smaller than the body
    return hu


def test_body_mask_fills_lung_and_excludes_couch():
    body = body_mask(_phantom(), -500)
    assert body[:, 20, 20].all()              # lung hole filled
    assert not body[:, 37, 20].any()          # couch is not the largest component
    assert not body[:, 0, 0].any()


def test_air_excludes_padding_and_couch_and_fat_peak():
    hu = _phantom()
    body = body_mask(hu, -500)
    assert air_outside_body(hu, body, -500, -1500) == -1000
    assert fat_peak(hu, body, [-200, -30], 3) == -100


def test_per_center_agreement_flag():
    df = pd.DataFrame({"center": ["S1", "S1", "S2", "S2"], "air_hu": [-1000, -1002, -995, -997],
                       "fat_hu": [-100, -98, -60, -62], "lung_hu": [-850, -840, -800, -790]})
    pc = per_center(df, 20).drop_duplicates("tissue").set_index("tissue")
    assert bool(pc.loc["air_hu", "centers_agree"]) and not bool(pc.loc["fat_hu", "centers_agree"])


def test_fat_peak_ignores_soft_tissue_flank_at_window_edge():
    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(-105, 8, 2000), rng.normal(40, 15, 20000)])  # lean: little fat
    hu = np.round(vals).reshape(1, 1, -1)
    body = np.ones_like(hu, bool)
    assert abs(fat_peak(hu, body, [-200, -30], 3) - (-105)) <= 4
    assert np.isnan(fat_peak(np.full((1, 1, 50), 40.0), np.ones((1, 1, 50), bool), [-200, -30], 3))
