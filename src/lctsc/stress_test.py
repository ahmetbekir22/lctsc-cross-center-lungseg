"""Extension E8: synthetic intensity stress test (docs/extension_plan.md, amendment 1).

Usage (after training; inference only):
  python -m lctsc.stress_test --device cpu --threads 4
  python -m lctsc.stress_test --config configs/arch_unet_mitb0.yaml

Question: did augmentation B make the model robust to intensity shifts at all? The augmentation's own
transform, HU' = HU * s + b before clipping, is applied to every test CT at inference only, over a grid
fixed in the config (shifts at s = 1, scales at b = 0, plus the unshifted reference). Everything else
is exactly as in lctsc.evaluate (every slice, logits upsampled to 512, threshold, volumetric Dice).

Outputs (<results_dir>/stress_test/):
  per_patient.csv  one row per (run, patient, condition): dice and dice minus the unshifted dice
  summary.csv      seed-mean per patient, then median / IQR of dice and of the drop, per model x eval set x condition
  h12.csv          H12 per eval set: mean drop of A and of B outside / inside the training range, B - A
Figure: <figures_dir>/stress_test.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from .config import REPO_ROOT, center_of, load_config  # noqa: E402
from .data import load_patient  # noqa: E402
from .evaluate import check_run_config, find_runs, load_run  # noqa: E402
from .metrics import dice  # noqa: E402
from .model import context_slices, grid_geometry, predict_volume  # noqa: E402
from .splits import load_splits, patients_in  # noqa: E402
from .summarize import EVAL_SETS, MODELS, _style, add_eval_set, check_complete, describe  # noqa: E402
from .train import pick_device  # noqa: E402


def conditions(st: dict) -> list[tuple[str, float, float]]:
    """(kind, s, b); the unshifted reference first."""
    return ([("reference", 1.0, 0.0)] + [("shift", 1.0, float(b)) for b in st["shifts_hu"]]
            + [("scale", float(s), 0.0) for s in st["scales"]])


def apply_shift(img_hu: np.ndarray, s: float, b: float) -> np.ndarray:
    """The augmentation transform, before clipping (clipping happens in normalize)."""
    return img_hu.astype(np.float32) * np.float32(s) + np.float32(b)


def in_training_range(s: float, b: float, aug: dict) -> bool:
    return aug["scale"][0] <= s <= aug["scale"][1] and aug["shift_hu"][0] <= b <= aug["shift_hu"][1]


def add_drop(df: pd.DataFrame) -> pd.DataFrame:
    """dice_drop = dice(condition) - dice(unshifted), per run and patient (negative = worse)."""
    ref = df[df.kind == "reference"].set_index(["run", "patient_id"]).dice
    return df.assign(dice_drop=df.dice.to_numpy() - ref.loc[list(zip(df.run, df.patient_id))].to_numpy())


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "eval_set", "patient_id", "kind", "s", "b", "in_range"]
    return df.groupby(keys, as_index=False)[["dice", "dice_drop"]].mean()


def summary_table(sm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, e, k, s, b, r), g in sm.groupby(["model", "eval_set", "kind", "s", "b", "in_range"]):
        rows.append({"model": m, "eval_set": e, "kind": k, "s": s, "b": b, "in_range": r,
                     **{f"dice_{x}": v for x, v in describe(g.dice).items()},
                     **{f"drop_{x}": v for x, v in describe(g.dice_drop).items() if x != "n"}})
    return pd.DataFrame(rows)


def h12_table(sm: pd.DataFrame, margin: float) -> pd.DataFrame:
    """Mean Dice drop (over patients and conditions) of A and B, inside and outside the training range."""
    shifted = sm[sm.kind != "reference"]
    rows = []
    for (e, r), g in shifted.groupby(["eval_set", "in_range"]):
        per_model = {m: g[g.model == m].groupby("patient_id").dice_drop.mean() for m in MODELS}
        a, b = per_model[MODELS[0]], per_model[MODELS[1]]
        worst = g.groupby(["model", "kind", "s", "b"]).dice_drop.median().groupby("model").min()
        rows.append({"eval_set": e, "in_training_range": r, "n_patients": len(a),
                     "mean_drop_A": a.mean(), "mean_drop_B": b.mean(), "B_minus_A": (b - a.loc[b.index]).mean(),
                     "worst_median_drop_A": worst.get(MODELS[0]), "worst_median_drop_B": worst.get(MODELS[1]),
                     "A_within_margin": bool(worst.get(MODELS[0]) >= -margin),
                     "B_within_margin": bool(worst.get(MODELS[1]) >= -margin)})
    return pd.DataFrame(rows)


def plot(sm: pd.DataFrame, aug: dict, colors: dict, out) -> None:
    sets = list(EVAL_SETS.values())
    kinds = [("shift", "b", "HU shift b (s = 1)", aug["shift_hu"]), ("scale", "s", "HU scale s (b = 0)", aug["scale"])]
    fig, axes = plt.subplots(len(sets), 2, figsize=(10, 6.4), sharey=True, sharex="col", constrained_layout=True)
    for i, es in enumerate(sets):
        for j, (kind, col, xlabel, rng) in enumerate(kinds):
            ax = axes[i, j]
            ax.axvspan(rng[0], rng[1], color="#eeeeee", zorder=0, label="training range" if (i, j) == (0, 0) else None)
            for m in MODELS:
                g = sm[(sm.model == m) & (sm.eval_set == es) & sm.kind.isin([kind, "reference"])]
                q = g.groupby(col).dice.quantile([0.25, 0.5, 0.75]).unstack()
                ax.fill_between(q.index, q[0.25], q[0.75], color=colors[m], alpha=0.15, linewidth=0)
                ax.plot(q.index, q[0.5], color=colors[m], linewidth=2, marker="o", markersize=4,
                        label=m if (i, j) == (0, 0) else None)
            n = sm[sm.eval_set == es].patient_id.nunique()
            ax.set_title(f"{es} (n={n})", fontsize=10, loc="left")
            if i == len(sets) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel("Dice (median, IQR band)")
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower center")
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: best available)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ec, tc, st, aug = cfg["evaluate"], cfg["train"], cfg["stress_test"], cfg["augmentation"]
    paths = cfg["paths"]
    device = torch.device(args.device) if args.device else pick_device()
    if args.threads:
        torch.set_num_threads(args.threads)

    runs = find_runs(REPO_ROOT / (args.runs_dir or ec["runs_dir"]))
    for r in runs:
        check_run_config(r, cfg)
    models = {r.name: load_run(r, cfg, device) for r in runs}
    ctx = context_slices(cfg)
    conds = conditions(st)
    print(f"Runs: {list(models)}  conditions: {len(conds)}  device: {device}", flush=True)

    splits = load_splits(paths["splits_csv"], cfg)
    patients = [(s, p) for s in ec["splits"] for p in patients_in(splits, s)]
    rows = []
    for i, (split, pid) in enumerate(patients, 1):
        d = load_patient(paths["processed_dir"], pid)
        ref = d["mask_full"]
        for kind, s, b in conds:
            img = apply_shift(d["img"], s, b)
            for name, (model, meta) in models.items():
                pred = predict_volume(model, img, ref.shape[1:], cfg["intensity"]["hu_clip"], device,
                                      tc["threshold"], batch_size=ec["batch_size"], context_slices=ctx,
                                      **grid_geometry(d))
                rows.append({"run": name, "model": meta["model"], "seed": meta["seed"], "patient_id": pid,
                             "center": center_of(pid), "split": split, "kind": kind, "s": s, "b": b,
                             "in_range": in_training_range(s, b, aug), "dice": dice(pred, ref)})
        print(f"[{i}/{len(patients)}] {pid} done", flush=True)

    df = add_eval_set(add_drop(pd.DataFrame(rows)))
    check_complete(df[df.kind == "reference"])
    out_dir = paths["results_dir"] / "stress_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_patient.csv", index=False)
    sm = seed_mean(df)
    summary_table(sm).to_csv(out_dir / "summary.csv", index=False)
    h12_table(sm, st["margin"]).to_csv(out_dir / "h12.csv", index=False)
    paths["figures_dir"].mkdir(parents=True, exist_ok=True)
    plot(sm, aug, cfg["summarize"]["colors"], paths["figures_dir"] / "stress_test.png")
    print(f"Wrote {out_dir} and {paths['figures_dir'] / 'stress_test.png'}")


if __name__ == "__main__":
    main()
