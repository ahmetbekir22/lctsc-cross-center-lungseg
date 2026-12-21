"""Tables and figures from results/per_patient_dice.csv (+ runs/*/history.csv).

Usage:
  python -m lctsc.summarize
  python -m lctsc.summarize --config other.yaml --no-examples

Per-patient Dice is first averaged over seeds (one value per patient and model), so n = patients.
Per-seed medians are reported separately to show seed variability.

Outputs (results/):
  summary_dice.csv         n, median, IQR, mean, min, max per model x eval set (seed-averaged)
  summary_dice_by_seed.csv same, per seed
  paired_delta.csv         per patient: Dice A, Dice B, delta B-A (seed mean and per seed)
  paired_delta_summary.csv per eval set: median delta, IQR, #improved / #worsened, Wilcoxon p
  s3_spacing_subgroup.csv  S3 split by pixel spacing (same scale as S1/S2 vs larger) - descriptive
Figures (figures/): val_curves.png, dice_paired.png, s3_examples.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from .config import REPO_ROOT, load_config  # noqa: E402

MODELS = ("A_baseline", "B_intensity")
EVAL_SETS = {"test": "internal_test_S1S2", "external_test": "external_S3"}


def describe(x: pd.Series) -> dict:
    x = x.dropna()
    return {"n": len(x), "median": x.median(), "q1": x.quantile(0.25), "q3": x.quantile(0.75),
            "iqr": x.quantile(0.75) - x.quantile(0.25), "mean": x.mean(), "min": x.min(), "max": x.max()}


def check_complete(df: pd.DataFrame) -> None:
    """Both models must have the same seeds and every patient for every run (paired design)."""
    seeds = {m: set(df.loc[df.model == m, "seed"]) for m in MODELS}
    if any(not s for s in seeds.values()) or seeds[MODELS[0]] != seeds[MODELS[1]]:
        raise SystemExit(f"Unpaired runs, seeds per model: {seeds}")
    counts = df.groupby("run").patient_id.nunique()
    if counts.nunique() != 1:
        raise SystemExit(f"Runs evaluated on different patient sets: {counts.to_dict()}")
    if df.duplicated(["run", "patient_id"]).any():
        raise SystemExit("Duplicate (run, patient) rows")


def add_eval_set(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(eval_set=df.split.map(EVAL_SETS))


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "eval_set", "patient_id", "center", "pixel_spacing_mm"]
    return df.groupby(keys, as_index=False).agg(dice=("dice", "mean"), dice_sd_seeds=("dice", "std"))


def summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled = pd.DataFrame([{"model": m, "eval_set": e, **describe(g.dice)}
                           for (m, e), g in seed_mean(df).groupby(["model", "eval_set"])])
    by_seed = pd.DataFrame([{"model": m, "eval_set": e, "seed": s, **describe(g.dice)}
                            for (m, e, s), g in df.groupby(["model", "eval_set", "seed"])])
    return pooled, by_seed


def paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: seed-mean Dice of A and B, delta B-A, and the per-seed deltas."""
    sm = seed_mean(df).pivot_table(index=["eval_set", "patient_id", "center", "pixel_spacing_mm"],
                                   columns="model", values="dice").reset_index()
    sm["delta"] = sm[MODELS[1]] - sm[MODELS[0]]
    per_seed = df.pivot_table(index="patient_id", columns=["model", "seed"], values="dice")
    for s in sorted(df.seed.unique()):
        sm[f"delta_s{s}"] = sm.patient_id.map(per_seed[(MODELS[1], s)] - per_seed[(MODELS[0], s)])
    sm["seeds_agree_sign"] = sm.filter(like="delta_s").apply(lambda r: len(set(np.sign(r))) == 1, axis=1)
    return sm.rename(columns={MODELS[0]: "dice_A", MODELS[1]: "dice_B"}).sort_values(["eval_set", "delta"])


def delta_summary(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e, g in paired.groupby("eval_set"):
        d = g.delta
        p = wilcoxon(d).pvalue if len(d) > 0 and (d != 0).any() else np.nan
        rows.append({"eval_set": e, **{f"delta_{k}": v for k, v in describe(d).items()},
                     "n_improved": int((d > 0).sum()), "n_worsened": int((d < 0).sum()),
                     "n_seed_consistent": int(g.seeds_agree_sign.sum()), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def spacing_subgroup(paired: pd.DataFrame, same_scale_mm: float) -> pd.DataFrame:
    s3 = paired[paired.eval_set == EVAL_SETS["external_test"]].copy()
    s3["scale_group"] = np.where(np.isclose(s3.pixel_spacing_mm, same_scale_mm),
                                 "same_as_S1S2", "larger_spacing")
    return pd.DataFrame([{"scale_group": k, "n": len(g), "spacing_mm_range": f"{g.pixel_spacing_mm.min():.3f}-"
                          f"{g.pixel_spacing_mm.max():.3f}", "median_dice_A": g.dice_A.median(),
                          "median_dice_B": g.dice_B.median(), "median_delta": g.delta.median()}
                         for k, g in s3.groupby("scale_group")])


# ---------------------------------------------------------------- figures

def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_val_curves(runs_dir: Path, colors: dict, ymin: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    off_scale, ymax = [], ymin
    for h in sorted(runs_dir.glob("*/history.csv")):
        name = h.parent.name
        model = next((m for m in MODELS if name.startswith(m)), None)
        if model is None or name.endswith("_overfit"):
            continue
        hist = pd.read_csv(h)
        ax.plot(hist.epoch, hist.val_dice_mean, color=colors[model], linewidth=1.5, alpha=0.85)
        best = hist.loc[hist.val_dice_mean.idxmax()]
        ax.scatter(best.epoch, best.val_dice_mean, s=40, color=colors[model], edgecolor="white",
                   linewidth=1.5, zorder=3)
        ymax = max(ymax, hist.val_dice_mean.max())
        off_scale += [f"{name} epoch {int(r.epoch)}: {r.val_dice_mean:.3f}"
                      for r in hist[hist.val_dice_mean < ymin].itertuples()]
    for m in MODELS:
        ax.plot([], [], color=colors[m], linewidth=2, label=m)
    ax.set_xlabel("epoch (dot = selected best epoch)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel("val Dice (S1+S2, mean of patients)")
    ax.set_ylim(ymin, ymax + 0.1 * (ymax - ymin))
    if off_scale:
        ax.text(0.02, 0.03, "off scale: " + "; ".join(off_scale), transform=ax.transAxes,
                fontsize=7, color="#555555")
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_paired(paired: pd.DataFrame, colors: dict, out: Path) -> None:
    """Per-patient seed-mean Dice, A vs B, lines join the same patient."""
    sets = [e for e in EVAL_SETS.values() if e in set(paired.eval_set)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.2 * len(sets), 3.6), squeeze=False)
    for ax, e in zip(axes[0], sets):
        g = paired[paired.eval_set == e]
        for _, r in g.iterrows():
            ax.plot([0, 1], [r.dice_A, r.dice_B], color="#b0b0b0", linewidth=1, zorder=1)
        for x, (col, m) in enumerate([("dice_A", MODELS[0]), ("dice_B", MODELS[1])]):
            ax.scatter(np.full(len(g), x), g[col], s=36, color=colors[m], edgecolor="white",
                       linewidth=1.5, zorder=2)
            ax.hlines(g[col].median(), x - 0.18, x + 0.18, color="#333333", linewidth=2, zorder=3)
        ax.set_xticks([0, 1], ["A baseline", "B intensity"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(f"{e}  (n={len(g)})", fontsize=10)
        _style(ax)
    axes[0][0].set_ylabel("volumetric Dice (mean of seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_s3_examples(paired: pd.DataFrame, cfg: dict, runs_dir: Path, out: Path) -> None:
    """S3 patients with the largest and smallest seed-mean delta (B-A), one checkpoint seed.

    The slice shown is the one where A and B disagree most (display only, not used for any metric).
    """
    import torch

    from .data import load_patient
    from .evaluate import load_run
    from .model import context_slices, grid_geometry, predict_volume
    from .train import MODEL_NAMES, pick_device

    sc, colors = cfg["summarize"], cfg["summarize"]["colors"]
    s3 = paired[paired.eval_set == EVAL_SETS["external_test"]].sort_values("delta")
    if s3.empty:
        return
    picks = [("largest B-A", s3.iloc[-1]), ("smallest B-A", s3.iloc[0])]
    device = pick_device()
    seed = sc["example_seed"]
    models = {m: load_run(runs_dir / f"{m}_s{seed}", cfg, device)[0] for m in MODEL_NAMES.values()}
    lo, hi = cfg["intensity"]["hu_clip"]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.8))
    for ax, (label, row) in zip(axes, picks):
        d = load_patient(cfg["paths"]["processed_dir"], row.patient_id)
        ref = d["mask_full"]
        with torch.no_grad():
            preds = {m: predict_volume(mod, d["img"], ref.shape[1:], (lo, hi), device,
                                       cfg["train"]["threshold"], cfg["evaluate"]["batch_size"],
                                       context_slices=context_slices(cfg), **grid_geometry(d))
                     for m, mod in models.items()}
        disagreement = (preds[MODELS[0]] != preds[MODELS[1]]).reshape(len(ref), -1).sum(1)
        z = int(disagreement.argmax())
        h, w = ref.shape[1:]
        ax.imshow(d["img"][z], cmap="gray", vmin=lo, vmax=hi, extent=(0, w, h, 0))
        ax.contour(ref[z], levels=[0.5], colors=[colors["reference"]], linewidths=1.6)
        for m in MODELS:
            ax.contour(preds[m][z], levels=[0.5], colors=[colors[m]], linewidths=1.2)
        ax.set_title(f"{label}: {row.patient_id.split('-', 2)[2]}  (delta {row.delta:+.3f})\n"
                     f"Dice A {row.dice_A:.3f}  B {row.dice_B:.3f}  (slice {z})", fontsize=9)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=colors[k], linewidth=2) for k in ("reference", *MODELS)]
    fig.legend(handles, ["reference", "A baseline", "B intensity"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.5, 0.01, f"contours: checkpoint seed {seed}; Dice: mean over seeds; "
             "slice = largest A/B disagreement", ha="center", fontsize=8, color="#555555")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.06)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--out-dir", default=None, help="tables and figures go here (default results/ and figures/)")
    ap.add_argument("--no-examples", action="store_true", help="skip the S3 example figure (needs checkpoints)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    inp = Path(args.inp) if args.inp else REPO_ROOT / cfg["evaluate"]["per_patient_csv"]
    runs_dir = REPO_ROOT / (args.runs_dir or cfg["evaluate"]["runs_dir"])
    res_dir = Path(args.out_dir) if args.out_dir else cfg["paths"]["results_dir"]
    fig_dir = Path(args.out_dir) if args.out_dir else cfg["paths"]["figures_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = add_eval_set(pd.read_csv(inp))
    check_complete(df)
    pooled, by_seed = summary_tables(df)
    paired = paired_deltas(df)
    dsum = delta_summary(paired)
    sub = spacing_subgroup(paired, cfg["summarize"]["same_scale_spacing_mm"])

    for name, t in [("summary_dice", pooled), ("summary_dice_by_seed", by_seed), ("paired_delta", paired),
                    ("paired_delta_summary", dsum), ("s3_spacing_subgroup", sub)]:
        t.to_csv(res_dir / f"{name}.csv", index=False, float_format="%.4f")

    colors = cfg["summarize"]["colors"]
    plot_val_curves(runs_dir, colors, cfg["summarize"]["val_curve_ymin"], fig_dir / "val_curves.png")
    plot_paired(paired, colors, fig_dir / "dice_paired.png")
    if not args.no_examples:
        plot_s3_examples(paired, cfg, runs_dir, fig_dir / "s3_examples.png")

    with pd.option_context("display.width", 160, "display.precision", 4):
        print(pooled[["model", "eval_set", "n", "median", "q1", "q3"]].to_string(index=False))
        print(dsum[["eval_set", "delta_n", "delta_median", "delta_q1", "delta_q3",
                    "n_improved", "n_worsened", "wilcoxon_p"]].to_string(index=False))
    print(f"Tables -> {res_dir}   figures -> {fig_dir}")


if __name__ == "__main__":
    main()
