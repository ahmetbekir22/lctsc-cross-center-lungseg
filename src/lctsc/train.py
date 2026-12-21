"""Train one model (A = baseline, B = intensity augmentation) with one seed.

Usage:
  python -m lctsc.train --aug none --seed 0
  python -m lctsc.train --aug intensity --seed 0
  python -m lctsc.train --config configs/scale_zoom.yaml --aug zoom --seed 0   # extension E4, model D
  python -m lctsc.train --aug none --seed 0 --epochs 2                         # smoke test
  python -m lctsc.train --aug none --seed 0 --overfit LCTSC-Train-S1-001 --epochs 15  # sanity

Outputs runs/<A_baseline|B_intensity|D_zoom>_s<seed>/: best.pt, history.csv, config.yaml, meta.json.
Runs with --epochs or --overfit go to runs_smoke/ by default, so they can never be mistaken
for experiment runs. A finished run is never overwritten without --overwrite.
Only train and val patients are ever loaded here; external-center patients are refused.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .config import REPO_ROOT, center_of, load_config
from .data import IntensityAug, SliceDataset, ZoomAug, load_patient
from .model import DiceBCELoss, build_model, context_slices, volume_dice
from .splits import load_splits, patients_in

MODEL_NAMES = {"none": "A_baseline", "intensity": "B_intensity", "zoom": "D_zoom"}


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool | None:
    """True if source files differ from HEAD or are uncommitted (results would not match the recorded hash)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal",
                                       "--", "src", "configs", "scripts", "splits"], cwd=REPO_ROOT, text=True)
        return bool(out.strip())
    except Exception:
        return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--aug", choices=list(MODEL_NAMES), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--overfit", default=None, help="train AND validate on this single patient (sanity check)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--overwrite", action="store_true", help="replace an already finished run")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tc, paths = cfg["train"], cfg["paths"]
    epochs = tc["epochs"] if args.epochs is None else args.epochs
    if epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    seed_everything(args.seed)
    device = pick_device()

    if args.overfit:
        train_ids = val_ids = [args.overfit]
    else:
        splits = load_splits(paths["splits_csv"], cfg)
        train_ids, val_ids = patients_in(splits, "train"), patients_in(splits, "val")
    external = set(cfg["split"]["external_centers"])
    if any(center_of(p) in external for p in train_ids + val_ids):
        raise SystemExit("Refusing to load external-center patients during training")

    name = MODEL_NAMES[args.aug] + f"_s{args.seed}" + ("_overfit" if args.overfit else "")
    is_smoke = args.epochs is not None or args.overfit is not None
    run_dir = REPO_ROOT / (args.run_dir or ("runs_smoke" if is_smoke else cfg["evaluate"]["runs_dir"])) / name
    if (run_dir / "meta.json").exists() and not args.overwrite:
        raise SystemExit(f"{run_dir} is already finished; pass --overwrite to retrain it")
    run_dir.mkdir(parents=True, exist_ok=True)

    hu_clip = cfg["intensity"]["hu_clip"]
    aug = IntensityAug(**cfg["augmentation"]) if args.aug == "intensity" else None
    if args.aug == "zoom" and "zoom_augmentation" not in cfg:
        raise SystemExit("--aug zoom needs a zoom_augmentation section (configs/scale_zoom.yaml)")
    zoom = ZoomAug(**cfg["zoom_augmentation"]) if args.aug == "zoom" else None
    ctx = context_slices(cfg)
    train_ds = SliceDataset(paths["processed_dir"], train_ids, hu_clip, aug=aug, context_slices=ctx, zoom=zoom)
    val_patients = {p: load_patient(paths["processed_dir"], p) for p in val_ids}
    loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tc["num_workers"], generator=torch.Generator().manual_seed(args.seed))

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceBCELoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if k != "paths"}, f, sort_keys=False)
    meta = {"model": MODEL_NAMES[args.aug], "aug": args.aug, "seed": args.seed, "epochs": epochs,
            "train_patients": train_ids, "val_patients": val_ids, "n_train_slices": len(train_ds),
            "device": str(device), "git": git_hash(), "git_dirty": git_dirty(), "torch": str(torch.__version__),
            "python": platform.python_version(), "config_path": cfg["_config_path"]}
    print(json.dumps({k: v for k, v in meta.items() if "patients" not in k}))

    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
            n += len(x)
        sched.step()

        val = {p: volume_dice(model, d, hu_clip, device, tc["threshold"], ctx) for p, d in val_patients.items()}
        val_mean = float(np.mean(list(val.values())))
        row = {"epoch": epoch, "train_loss": total / n, "val_dice_mean": val_mean,
               "val_dice_min": float(min(val.values())), "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = val_mean > best
        if improved:
            best = val_mean
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice_mean": val_mean,
                        "meta": meta}, run_dir / "best.pt")
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val dice {val_mean:.4f} "
              f"(min {row['val_dice_min']:.4f})  {row['seconds']}s{'  *' if improved else ''}", flush=True)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    meta.update(best_val_dice=best, best_epoch=int(max(history, key=lambda r: r["val_dice_mean"])["epoch"]))
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done. best val dice {best:.4f} at epoch {meta['best_epoch']} -> {run_dir}")


if __name__ == "__main__":
    main()
