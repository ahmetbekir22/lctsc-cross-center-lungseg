"""Evaluate every trained run on the internal test set (S1+S2) and the external center (S3).

Usage (after ALL training has finished; nothing here feeds back into training or selection):
  python -m lctsc.evaluate
  python -m lctsc.evaluate --config other.yaml      # e.g. a 1-epoch pipeline-test config

For each run in <runs_dir> (one per model x seed, best.pt = best val epoch) and each patient in the
configured splits, every slice of the CT volume is predicted, logits are upsampled to 512 and
thresholded, and volumetric Dice is computed against the original-resolution reference mask.
Output: one row per (run, patient) -> results/per_patient_dice.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .config import REPO_ROOT, center_of, load_config
from .data import load_patient
from .metrics import dice
from .model import build_model, context_slices, grid_geometry, predict_volume
from .splits import load_splits, patients_in
from .train import pick_device

EXPERIMENT_KEYS = ("preprocess", "split", "intensity", "augmentation", "zoom_augmentation", "model", "train")
SPACING_KEYS = ("target_spacing_mm", "canvas_size", "pad_hu")  # extension E4 (configs/scale_spacing.yaml)


def find_runs(runs_dir: Path) -> list[Path]:
    """Finished runs only (meta.json is written after the last epoch); sanity runs are skipped."""
    runs = sorted(d for d in runs_dir.iterdir()
                  if (d / "best.pt").exists() and (d / "meta.json").exists() and not d.name.endswith("_overfit"))
    if not runs:
        raise SystemExit(f"No finished runs in {runs_dir}")
    return runs


def check_run_config(run_dir: Path, cfg: dict) -> None:
    """A run must have been trained with the experiment settings currently in the config."""
    with open(run_dir / "config.yaml") as f:
        run_cfg = yaml.safe_load(f)
    diff = [k for k in EXPERIMENT_KEYS if run_cfg.get(k) != cfg.get(k)]
    if diff == ["preprocess"] and spacing_is_identity_for_training(run_cfg, cfg, run_dir):
        print(f"{run_dir.name}: plain-resize run evaluated with spacing normalization; it is the identity "
              f"for all its train/val patients, so the training data are the same")
        return
    if diff:
        raise SystemExit(f"{run_dir.name}: config sections {diff} differ from the current config")


def spacing_is_identity_for_training(run_cfg: dict, cfg: dict, run_dir: Path) -> bool:
    """Extension E4: a run trained on the plain resize may be evaluated with spacing normalization only
    when the normalization changes nothing for every one of its train/val patients (pixel spacing equal
    to the target): then its training data are byte-identical to what the spacing config produces."""
    pc, rc = cfg["preprocess"], run_cfg.get("preprocess") or {}
    target = pc.get("target_spacing_mm")
    if target is None or rc.get("target_spacing_mm") is not None:
        return False
    if {k: v for k, v in pc.items() if k not in SPACING_KEYS} != rc:
        return False
    with open(run_dir / "meta.json") as f:
        meta = json.load(f)
    for pid in meta["train_patients"] + meta["val_patients"]:
        with np.load(Path(cfg["paths"]["processed_dir"]) / f"{pid}.npz") as d:
            if not np.allclose(d["pixel_spacing"], target, rtol=0, atol=1e-6):
                return False
    return True


def load_run(run_dir: Path, cfg: dict, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = build_model({**cfg, "model": {**cfg["model"], "encoder_weights": None}})
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    with open(run_dir / "meta.json") as f:
        meta = json.load(f)
    if meta["epochs"] != cfg["train"]["epochs"]:
        raise SystemExit(f"{run_dir.name}: trained for {meta['epochs']} epochs, config says "
                         f"{cfg['train']['epochs']} (smoke run in the experiment runs dir?)")
    return model, meta


def volume_ml(mask: np.ndarray, pixel_spacing, slice_spacing) -> float:
    voxel_mm3 = float(pixel_spacing[0]) * float(pixel_spacing[1]) * float(slice_spacing)
    return float(mask.sum()) * voxel_mm3 / 1000.0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ec, tc = cfg["evaluate"], cfg["train"]
    runs_dir = REPO_ROOT / (args.runs_dir or ec["runs_dir"])
    out = Path(args.out) if args.out else REPO_ROOT / ec["per_patient_csv"]
    device = pick_device()

    runs = find_runs(runs_dir)
    for r in runs:
        check_run_config(r, cfg)
    models = {r.name: load_run(r, cfg, device) for r in runs}
    dirty = [n for n, (_, m) in models.items() if m.get("git_dirty")]
    if dirty:
        print(f"WARNING: trained with uncommitted code: {dirty}")
    print(f"Runs: {list(models)}  device: {device}")

    splits = load_splits(cfg["paths"]["splits_csv"], cfg)
    patients = [(s, p) for s in ec["splits"] for p in patients_in(splits, s)]

    rows = []
    for i, (split, pid) in enumerate(patients, 1):
        d = load_patient(cfg["paths"]["processed_dir"], pid)
        ref = d["mask_full"]
        ps, ss = d["pixel_spacing"], d["slice_spacing"]
        for name, (model, meta) in models.items():
            pred = predict_volume(model, d["img"], ref.shape[1:], cfg["intensity"]["hu_clip"], device,
                                  tc["threshold"], batch_size=ec["batch_size"],
                                  context_slices=context_slices(cfg), **grid_geometry(d))
            rows.append({
                "run": name, "model": meta["model"], "seed": meta["seed"], "best_epoch": meta["best_epoch"],
                "patient_id": pid, "center": center_of(pid), "split": split,
                "pixel_spacing_mm": float(ps[0]), "slice_spacing_mm": float(ss), "n_slices": len(ref),
                "dice": dice(pred, ref), "ref_ml": volume_ml(ref, ps, ss), "pred_ml": volume_ml(pred, ps, ss),
            })
        print(f"[{i}/{len(patients)}] {pid} done", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
