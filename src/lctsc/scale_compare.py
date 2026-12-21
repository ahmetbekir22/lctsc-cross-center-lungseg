"""Extension E4 analysis: does the in-plane scale difference explain part of the S3 gap? (H7-H9)

Usage (after evaluate has been run for configs/scale_spacing.yaml and configs/scale_zoom.yaml):
  python -m lctsc.scale_compare

Models (docs/extension_plan.md): A plain resize, C spacing-normalized, D plain resize + random zoom,
E spacing-normalized + intensity aug. Per-patient Dice is averaged over seeds first (n = patients).
A comparison whose model has no results yet is skipped with a note, so C/E can be analysed before D
has finished training.

Outputs (scale_experiment.results_dir):
  summary.csv      n, median, IQR, mean, min, max per model x eval set
  comparisons.csv  per comparison x eval set: mean/median paired delta, bootstrap 95 % and 90 % CI of
                   the mean, #improved/#worsened, Wilcoxon p, CI95 > 0, equivalence (90 % CI in +-margin)
  subgroups.csv    S3 per comparison, split by pixel spacing (same as S1/S2 vs larger), descriptive
  h8.csv           share of C's mean S3 gain over A that D recovers, with bootstrap 95 % CI
  per_patient.csv  seed-mean Dice per patient and model
Figure (scale_experiment.figures_dir): scale_deltas.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from .config import REPO_ROOT, load_config  # noqa: E402
from .summarize import EVAL_SETS, describe  # noqa: E402

KEYS = ["eval_set", "patient_id", "center", "pixel_spacing_mm"]


def load_models(models: dict) -> pd.DataFrame:
    """Long table: one row per (label, run, patient). Labels whose csv/model is missing are skipped."""
    frames = []
    for label, (csv, model) in models.items():
        path = REPO_ROOT / csv
        if not path.exists():
            print(f"NOTE: {label}: {csv} not found, skipped")
            continue
        df = pd.read_csv(path)
        df = df[df.model == model]
        if df.empty:
            print(f"NOTE: {label}: no rows for model {model} in {csv}, skipped")
            continue
        frames.append(df.assign(label=label, eval_set=df.split.map(EVAL_SETS)))
    if not frames:
        raise SystemExit("No model results found")
    return pd.concat(frames, ignore_index=True)


def seed_mean(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby("label").seed.nunique()
    if counts.nunique() != 1:
        print(f"NOTE: seeds per model differ: {counts.to_dict()}")
    if df.duplicated(["label", "run", "patient_id"]).any():
        raise SystemExit("Duplicate (model, run, patient) rows")
    return df.groupby(["label"] + KEYS, as_index=False).dice.mean()


def bootstrap_means(*deltas: np.ndarray, n: int, seed: int) -> np.ndarray:
    """(n, len(deltas)) bootstrap means; all arrays are resampled with the same patient indices."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas[0]), size=(n, len(deltas[0])))
    return np.stack([d[idx].mean(axis=1) for d in deltas], axis=1)


def paired(sm: pd.DataFrame, new: str, ref: str) -> pd.DataFrame:
    wide = sm[sm.label.isin([new, ref])].pivot_table(index=KEYS, columns="label", values="dice").reset_index()
    if wide[[new, ref]].isna().any().any():
        raise SystemExit(f"{new} vs {ref}: unpaired patients")
    return wide.assign(delta=wide[new] - wide[ref])


def compare(sm: pd.DataFrame, comparisons, n_boot: int, seed: int, margin: float) -> pd.DataFrame:
    rows, have = [], set(sm.label)
    for new, ref, hyp in comparisons:
        if not {new, ref} <= have:
            print(f"NOTE: {new} - {ref} ({hyp}) skipped, missing results")
            continue
        for e, g in paired(sm, new, ref).groupby("eval_set"):
            d = g.delta.to_numpy()
            boot = bootstrap_means(d, n=n_boot, seed=seed)[:, 0]
            lo95, hi95 = np.percentile(boot, [2.5, 97.5])
            lo90, hi90 = np.percentile(boot, [5, 95])
            rows.append({"comparison": f"{new}-{ref}", "hypothesis": hyp, "eval_set": e, "n": len(d),
                         "mean_delta": d.mean(), "median_delta": np.median(d),
                         "ci95_low": lo95, "ci95_high": hi95, "ci90_low": lo90, "ci90_high": hi90,
                         "n_improved": int((d > 0).sum()), "n_worsened": int((d < 0).sum()),
                         "wilcoxon_p": wilcoxon(d).pvalue if (d != 0).any() else np.nan,
                         "ci95_above_0": bool(lo95 > 0),
                         "equivalent": bool(-margin < lo90 and hi90 < margin)})
    return pd.DataFrame(rows)


def subgroups(sm: pd.DataFrame, comparisons, same_scale_mm: float) -> pd.DataFrame:
    rows, have = [], set(sm.label)
    for new, ref, hyp in comparisons:
        if not {new, ref} <= have:
            continue
        pr = paired(sm, new, ref)
        s3 = pr[pr.eval_set == EVAL_SETS["external_test"]]
        group = np.where(np.isclose(s3.pixel_spacing_mm, same_scale_mm), "same_as_S1S2", "larger_spacing")
        for k, g in s3.groupby(group):
            rows.append({"comparison": f"{new}-{ref}", "hypothesis": hyp, "scale_group": k, "n": len(g),
                         "spacing_mm_range": f"{g.pixel_spacing_mm.min():.3f}-{g.pixel_spacing_mm.max():.3f}",
                         "mean_delta": g.delta.mean(), "median_delta": g.delta.median(),
                         "n_improved": int((g.delta > 0).sum()), "n_worsened": int((g.delta < 0).sum())})
    return pd.DataFrame(rows)


def h8(sm: pd.DataFrame, n_boot: int, seed: int, fraction: float) -> pd.DataFrame:
    """Share of C's mean S3 gain over A that D recovers: mean(D-A) / mean(C-A)."""
    if not {"A", "C", "D"} <= set(sm.label):
        print("NOTE: H8 skipped, needs A, C and D")
        return pd.DataFrame()
    s3 = sm[sm.eval_set == EVAL_SETS["external_test"]]
    w = s3.pivot_table(index="patient_id", columns="label", values="dice")[["A", "C", "D"]].dropna()
    gain_c, gain_d = (w.C - w.A).to_numpy(), (w.D - w.A).to_numpy()
    boot = bootstrap_means(gain_c, gain_d, n=n_boot, seed=seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = boot[:, 1] / boot[:, 0]
    ratio = gain_d.mean() / gain_c.mean()
    lo, hi = np.percentile(ratios[np.isfinite(ratios)], [2.5, 97.5])
    return pd.DataFrame([{"n": len(w), "mean_gain_C": gain_c.mean(), "mean_gain_D": gain_d.mean(),
                          "share_recovered": ratio, "ci95_low": lo, "ci95_high": hi,
                          "recovers_at_least": fraction, "h8_point_estimate_met": bool(ratio >= fraction),
                          "note": "unstable if C's gain is near 0 (see comparisons.csv)"}])


def plot(sm: pd.DataFrame, colors: dict, out) -> None:
    """Paired delta vs A per patient: internal test (left) and S3 against pixel spacing (right)."""
    labels = [m for m in colors if m in set(sm.label)]
    if "A" not in set(sm.label) or not labels:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 2]})
    for ax, (key, title) in zip(axes, [("test", "Internal test (S1+S2)"), ("external_test", "External S3")]):
        part = sm[sm.eval_set == EVAL_SETS[key]]
        for j, m in enumerate(labels):
            d = paired(part, m, "A")
            if key == "test":
                x = np.full(len(d), j) + np.linspace(-0.15, 0.15, len(d))
            else:
                x = d.pixel_spacing_mm + (j - (len(labels) - 1) / 2) * 0.012
            ax.scatter(x, d.delta, s=36, color=colors[m], edgecolor="white", linewidth=1.5,
                       label=f"{m} − A", zorder=3)
        ax.axhline(0, color="#888888", linewidth=1, zorder=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Dice difference vs A (seed mean)")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_xticks(range(len(labels)), [f"{m} − A" for m in labels])
    axes[1].set_xlabel("S3 pixel spacing (mm); S1/S2 = 0.977")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sc = cfg["scale_experiment"]
    out_dir, fig_dir = REPO_ROOT / sc["results_dir"], REPO_ROOT / sc["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    sm = seed_mean(load_models(sc["models"]))
    same_mm = cfg["summarize"]["same_scale_spacing_mm"]
    summary = pd.DataFrame([{"model": m, "eval_set": e, **describe(g.dice)}
                            for (m, e), g in sm.groupby(["label", "eval_set"])])
    comp = compare(sm, sc["comparisons"], sc["bootstrap_n"], sc["bootstrap_seed"], sc["margin"])
    sub = subgroups(sm, sc["comparisons"], same_mm)
    h8_table = h8(sm, sc["bootstrap_n"], sc["bootstrap_seed"], sc["h8_fraction"])

    summary.to_csv(out_dir / "summary.csv", index=False)
    comp.to_csv(out_dir / "comparisons.csv", index=False)
    sub.to_csv(out_dir / "subgroups.csv", index=False)
    h8_table.to_csv(out_dir / "h8.csv", index=False)
    sm.pivot_table(index=KEYS, columns="label", values="dice").reset_index().to_csv(
        out_dir / "per_patient.csv", index=False)
    plot(sm, sc["colors"], fig_dir / "scale_deltas.png")

    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary.to_string(index=False), comp.to_string(index=False), sub.to_string(index=False),
              h8_table.to_string(index=False), sep="\n\n")
    print(f"\nWrote {out_dir} and {fig_dir / 'scale_deltas.png'}")


if __name__ == "__main__":
    main()
