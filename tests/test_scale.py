"""Extension E4: spacing normalization, mapping predictions back, zoom augmentation, analysis."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

from lctsc.data import ZoomAug
from lctsc.evaluate import spacing_is_identity_for_training
from lctsc.metrics import dice
from lctsc.model import grid_geometry, to_original_grid
from lctsc.preprocess import lung_outside_window, normalize_spacing, resize_image, resize_mask
from lctsc.scale_compare import compare, h8, seed_mean

T = 0.9765625


def disc(n=512, r=100, cy=None, cx=None):
    yy, xx = np.mgrid[:n, :n]
    cy, cx = (n / 2 if cy is None else cy), (n / 2 if cx is None else cx)
    return ((yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2 <= r * r).astype(np.uint8)[None]


def test_spacing_normalization_is_identity_at_target_spacing():
    rng = np.random.default_rng(0)
    hu = rng.normal(-500, 300, size=(2, 512, 512)).astype(np.float32)
    out, window = normalize_spacing(hu, (T, T), T, 512, -1000, is_mask=False)
    assert out.tobytes() == hu.tobytes()
    assert np.allclose(window, [0, 512 * T, 0, 512 * T])


def test_spacing_normalization_rescales_anatomy_and_crops():
    ps = 1.25
    m = disc(r=100)
    out, window = normalize_spacing(m, (ps, ps), T, 512, 0, is_mask=True)
    assert out.shape == (1, 512, 512)
    r_new = np.sqrt(out.sum() / np.pi)
    assert r_new == pytest.approx(100 * ps / T, rel=0.01)       # 1.28 x larger in pixels
    assert window[1] - window[0] == pytest.approx(512 * T, rel=1e-3)  # canvas = 500 mm of the 640 mm FOV
    assert window[0] == pytest.approx((512 * ps - 512 * T) / 2, abs=ps)


def test_padding_when_spacing_is_smaller_than_target():
    out, window = normalize_spacing(np.zeros((1, 512, 512), np.float32), (0.8, 0.8), T, 512, -1000, is_mask=False)
    assert out.shape == (1, 512, 512) and out[0, 0, 0] == -1000 and window[0] < 0


def test_to_original_grid_matches_interpolate_for_full_window():
    logits = torch.randn(3, 1, 256, 256)
    ref = F.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
    out, inside = to_original_grid(logits, (512, 512), [0, 512 * T, 0, 512 * T], (T, T))
    assert inside.all()
    assert torch.allclose(out, ref, atol=1e-5)


def test_round_trip_through_normalized_grid_recovers_the_mask():
    ps = 1.367188
    m = disc(r=120, cx=230)
    norm, window = normalize_spacing(m, (ps, ps), T, 512, 0, is_mask=True)
    small = resize_mask(norm, 256).astype(np.float32)
    logits = torch.from_numpy(small)[:, None] * 20 - 10           # a perfect model on the model grid
    out, inside = to_original_grid(logits, (512, 512), window, (ps, ps))
    pred = ((torch.sigmoid(out) > 0.5) & inside).squeeze(1).numpy().astype(np.uint8)
    assert dice(pred, m) > 0.98
    assert lung_outside_window(m, (ps, ps), window) == 0.0


def test_lung_outside_window_counts_cropped_lung():
    ps = 1.367188
    m = disc(r=30, cx=20)                                          # at the left edge of a 700 mm FOV
    _, window = normalize_spacing(m, (ps, ps), T, 512, 0, is_mask=True)
    assert lung_outside_window(m, (ps, ps), window) > 0.5


def test_grid_geometry_only_for_spacing_normalized_patients():
    assert grid_geometry({"img": 0}) == {}
    g = grid_geometry({"window_mm": np.arange(4), "pixel_spacing": np.ones(2)})
    assert set(g) == {"window_mm", "pixel_spacing"}


def test_zoom_aug_scales_image_and_mask_together():
    x = torch.from_numpy(disc(256, 40)).float()
    y = x.clone()
    same_x, same_y = ZoomAug(prob=1.0, scale=(1.0, 1.0))(x, y)
    assert torch.allclose(same_x, x, atol=1e-4) and torch.equal(same_y, y)
    zx, zy = ZoomAug(prob=1.0, scale=(1.5, 1.5))(x, y)
    assert set(zy.unique().tolist()) <= {0.0, 1.0}
    assert zy.sum() / y.sum() == pytest.approx(1.5 ** 2, rel=0.05)
    assert dice((zx > 0.5).numpy(), zy.numpy()) > 0.97
    sx, _ = ZoomAug(prob=1.0, scale=(0.5, 0.5))(torch.ones(1, 256, 256), y)
    assert sx[0, 0, 0] == 0 and sx[0, 128, 128] == 1                 # area brought in is air (0)
    nx, ny = ZoomAug(prob=0.0, scale=(0.5, 0.5))(x, y)
    assert nx is x and ny is y


def _run(tmp_path, spacings, preprocess):
    proc = tmp_path / "proc"
    proc.mkdir(parents=True)
    for pid, ps in spacings.items():
        np.savez(proc / f"{pid}.npz", pixel_spacing=np.array([ps, ps]))
    run = tmp_path / "run"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"train_patients": list(spacings)[:1],
                                               "val_patients": list(spacings)[1:]}))
    run_cfg = {"preprocess": {"image_size": 256, "lung_rois": ["Lung_L"]}}
    (run / "config.yaml").write_text(yaml.safe_dump(run_cfg))
    cfg = {"preprocess": {**run_cfg["preprocess"], **preprocess}, "paths": {"processed_dir": proc}}
    return run_cfg, cfg, run


def test_spacing_identity_check(tmp_path):
    spacing = {"target_spacing_mm": T, "canvas_size": 512, "pad_hu": -1000}
    assert spacing_is_identity_for_training(*_run(tmp_path / "a", {"P1": T, "P2": T}, spacing))
    assert not spacing_is_identity_for_training(*_run(tmp_path / "b", {"P1": T, "P2": 1.17}, spacing))
    assert not spacing_is_identity_for_training(*_run(tmp_path / "c", {"P1": T, "P2": T}, {}))
    run_cfg, cfg, run = _run(tmp_path / "d", {"P1": T, "P2": T}, spacing)
    cfg["preprocess"]["image_size"] = 128                          # another preprocessing difference
    assert not spacing_is_identity_for_training(run_cfg, cfg, run)


def _long(gains):
    """Two S3 patients x 2 seeds per model; gains = {label: added Dice}."""
    rows = []
    for label, g in gains.items():
        for seed in (0, 1):
            for i, pid in enumerate(["P1", "P2", "P3"]):
                rows.append({"label": label, "run": f"{label}{seed}", "seed": seed, "patient_id": pid,
                             "center": "S3", "pixel_spacing_mm": 1.2, "eval_set": "external_S3",
                             "dice": 0.9 + 0.01 * i + g[i]})
    return pd.DataFrame(rows)


def test_compare_and_h8():
    sm = seed_mean(_long({"A": [0, 0, 0], "C": [0.02, 0.02, 0.02], "D": [0.01, 0.01, 0.01]}))
    comp = compare(sm, [["C", "A", "H7"], ["D", "A", "H8"], ["E", "C", "H9"]], 1000, 0, 0.005)
    assert list(comp.comparison) == ["C-A", "D-A"]                  # E missing -> skipped
    c = comp.iloc[0]
    assert c.mean_delta == pytest.approx(0.02) and c.ci95_above_0 and not c.equivalent and c.n_improved == 3
    t = h8(sm, 1000, 0, 0.5).iloc[0]
    assert t.share_recovered == pytest.approx(0.5) and t.h8_point_estimate_met


def test_to_original_grid_edges_equal_border_padding():
    logits = torch.randn(2, 1, 16, 16)
    window = [-3.0, 16 * T + 2.0, -1.0, 16 * T + 4.0]                 # original pixels beyond the edge centres
    out, _ = to_original_grid(logits, (20, 20), window, (T, T))
    h, w = 20, 20
    y = (torch.arange(h, dtype=torch.float64) + 0.5) * T
    x = (torch.arange(w, dtype=torch.float64) + 0.5) * T
    gy, gx = 2 * (y + 3.0) / (16 * T + 5.0) - 1, 2 * (x + 1.0) / (16 * T + 5.0) - 1
    grid = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), dim=-1).float()[None].expand(2, -1, -1, -1)
    ref = F.grid_sample(logits, grid, mode="bilinear", padding_mode="border", align_corners=False)
    assert torch.allclose(out, ref, atol=1e-5)
