"""Extension E2: descriptive error analysis of trained runs (docs/extension_plan.md).

Usage (after training; nothing here feeds back into training or model selection):
  python -m lctsc.error_analysis                                  # main study runs (U-Net)
  python -m lctsc.error_analysis --config configs/arch_unet_mitb0.yaml
  python -m lctsc.error_analysis --device cpu --threads 4         # leave the GPU to a running training

Predictions are made exactly as in lctsc.evaluate (every slice, logits upsampled to 512, threshold).
They are then compared with the original 512 reference mask in three ways:
  - false negatives / false positives by HU bin of the ORIGINAL 512 CT (read from DICOM, not the
    256 training image), so dense lung (e.g. consolidation, dependent atelectasis) can be separated
    from aerated lung;
  - Dice by z region: the reference lung's z extent split into equal thirds (base / middle / apex),
    plus false positives on slices outside that extent;
  - surface distances (HD95, ASSD) in mm, using the true pixel and slice spacing.

Outputs (<results_dir>/error_analysis/):
  surface_metrics.csv  one row per (run, patient): dice, hd95_mm, assd_mm, dense FN share
  hu_bins.csv          one row per (run, patient, HU bin): ref/pred voxels, tp, fn, fp
  z_regions.csv        one row per (run, patient, region): voxels, fn, fp, pooled and mean slice Dice
  summary.csv          seed-mean per patient, then n / median / IQR per model x eval set x metric
Figure (<figures_dir>/error_analysis.png): FN rate by HU bin and Dice by z region.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402

from .config import REPO_ROOT, center_of, load_config  # noqa: E402
from .data import load_patient  # noqa: E402
from .dicom_io import find_patient_files, load_ct_volume  # noqa: E402
from .evaluate import check_run_config, find_runs, load_run  # noqa: E402
from .metrics import dice  # noqa: E402
from .model import context_slices, grid_geometry, predict_volume  # noqa: E402
from .splits import load_splits, patients_in  # noqa: E402
from .summarize import EVAL_SETS, MODELS, _style, add_eval_set, check_complete, describe  # noqa: E402
from .train import pick_device  # noqa: E402

RUN_KEYS = ["run", "model", "seed", "patient_id", "center", "split"]


# ---------------------------------------------------------------- metrics (pure functions)

def hu_bin_labels(edges) -> list[str]:
    e = [f"{v:g}" for v in edges]
    return [f"<{e[0]}"] + [f"{a}..{b}" for a, b in zip(e[:-1], e[1:])] + [f">={e[-1]}"]


def hu_bin_counts(pred: np.ndarray, ref: np.ndarray, hu: np.ndarray, edges) -> pd.DataFrame:
    """Voxel counts per HU bin of the reference CT. Bin i holds edges[i-1] <= HU < edges[i]."""
    if not (pred.shape == ref.shape == hu.shape):
        raise ValueError(f"Shape mismatch {pred.shape} / {ref.shape} / {hu.shape}")
    pred, ref = pred.astype(bool), ref.astype(bool)
    idx = np.digitize(hu, edges)  # 0 .. len(edges)
    n = len(edges) + 1

    def count(m):
        return np.bincount(idx[m], minlength=n)

    return pd.DataFrame({"hu_bin": hu_bin_labels(edges), "ref_vox": count(ref), "pred_vox": count(pred),
                         "tp": count(pred & ref), "fn": count(ref & ~pred), "fp": count(pred & ~ref)})


def dense_fn_share(bins: pd.DataFrame, edges, dense_from_hu: float) -> float:
    """Share of all false-negative voxels that lie at HU >= dense_from_hu (NaN if there are none)."""
    if dense_from_hu not in edges:
        raise ValueError(f"dense_from_hu {dense_from_hu} must be one of the bin edges {list(edges)}")
    first_dense = list(edges).index(dense_from_hu) + 1
    total = bins.fn.sum()
    return float(bins.fn.iloc[first_dense:].sum() / total) if total else float("nan")


def z_region_metrics(pred: np.ndarray, ref: np.ndarray, positions: np.ndarray, names) -> pd.DataFrame:
    """Split the reference lung's z extent (by slice position) into len(names) equal parts, ordered
    by increasing position. Per part: pooled volumetric Dice and mean per-slice Dice. A last row
    'outside' counts false positives on slices outside the reference lung extent."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    lung = np.flatnonzero(ref.any(axis=(1, 2)))
    if len(lung) == 0:
        raise ValueError("Empty reference mask")
    z0, z1 = positions[lung].min(), positions[lung].max()
    inside = (positions >= z0) & (positions <= z1)
    rel = (positions - z0) / (z1 - z0) if z1 > z0 else np.zeros_like(positions)
    region = np.where(inside, np.minimum((rel * len(names)).astype(int), len(names) - 1), -1)

    rows = []
    for k, name in enumerate(names):
        sl = np.flatnonzero(region == k)
        p, r = pred[sl], ref[sl]
        rows.append({"region": name, "n_slices": len(sl), "ref_vox": int(r.sum()),
                     "fn": int((r & ~p).sum()), "fp": int((p & ~r).sum()),
                     "dice": dice(p, r) if len(sl) else float("nan"),
                     "slice_dice_mean": float(np.mean([dice(a, b) for a, b in zip(p, r)])) if len(sl) else float("nan")})
    out = ~inside
    rows.append({"region": "outside", "n_slices": int(out.sum()), "ref_vox": int(ref[out].sum()),
                 "fn": int((ref[out] & ~pred[out]).sum()), "fp": int((pred[out] & ~ref[out]).sum()),
                 "dice": float("nan"), "slice_dice_mean": float("nan")})
    return pd.DataFrame(rows)


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))


def surface_distances(pred: np.ndarray, ref: np.ndarray, spacing_zyx, percentile: float = 95) -> tuple[float, float]:
    """(HDp, ASSD) in mm over the pooled pred->ref and ref->pred surface distances (as in MedPy).
    Both masks empty -> (0, 0); exactly one empty -> (NaN, NaN)."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {ref.shape}")
    if not pred.any() and not ref.any():
        return 0.0, 0.0
    if not pred.any() or not ref.any():
        return float("nan"), float("nan")
    # Every surface voxel lies inside the union's bounding box, so cropping to it (plus one voxel)
    # keeps all distances exact while cutting the distance-transform cost.
    box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in ndimage.find_objects((pred | ref).astype(np.uint8))[0])
    sp, sr = _surface(pred[box]), _surface(ref[box])
    d_pr = ndimage.distance_transform_edt(~sr, sampling=spacing_zyx)[sp]
    d_rp = ndimage.distance_transform_edt(~sp, sampling=spacing_zyx)[sr]
    d = np.concatenate([d_pr, d_rp])
    return float(np.percentile(d, percentile)), float(d.mean())


# ---------------------------------------------------------------- per-patient analysis

def load_reference_ct(cfg: dict, pid: str, patient: dict) -> np.ndarray:
    """Original 512 HU volume from DICOM, checked against the preprocessed file (same slices, order)."""
    ct = load_ct_volume(find_patient_files(cfg["paths"]["raw_root"] / pid).ct_files)
    if ct.hu.shape != patient["mask_full"].shape or not np.allclose(ct.positions, patient["positions"]):
        raise SystemExit(f"{pid}: DICOM volume does not match the preprocessed file")
    return ct.hu


def analyse_prediction(pred, ref, hu, positions, spacing_zyx, ea: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    bins = hu_bin_counts(pred, ref, hu, ea["hu_bin_edges"])
    regions = z_region_metrics(pred, ref, positions, ea["z_regions"])
    hd, assd = surface_distances(pred, ref, spacing_zyx, ea["hd_percentile"])
    row = {"dice": dice(pred, ref), "hd_mm": hd, "assd_mm": assd,
           "fn_dense_share": dense_fn_share(bins, ea["hu_bin_edges"], ea["dense_from_hu"]),
           "fn_vox": int(bins.fn.sum()), "fp_vox": int(bins.fp.sum())}
    return row, bins, regions


# ---------------------------------------------------------------- summary and figure

def seed_mean_long(surface: pd.DataFrame, hu: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    """One value per (model, eval_set, patient, metric), averaged over seeds."""
    keys = ["model", "eval_set", "patient_id"]
    s = surface.melt(id_vars=keys + ["seed"], value_vars=["dice", "hd_mm", "assd_mm", "fn_dense_share"],
                     var_name="metric")
    h = hu.assign(metric="fn_rate_" + hu.hu_bin, value=hu.fn / hu.ref_vox.where(hu.ref_vox > 0))
    r = regions[regions.region != "outside"]
    r = pd.concat([r.assign(metric="dice_" + r.region, value=r.dice),
                   r.assign(metric="slice_dice_" + r.region, value=r.slice_dice_mean)])
    o = regions[regions.region == "outside"]
    o = o.assign(metric="fp_vox_outside", value=o.fp.astype(float))
    cols = keys + ["seed", "metric", "value"]
    long = pd.concat([s[cols], h[cols], r[cols], o[cols]])
    return long.groupby(keys + ["metric"], as_index=False, sort=False).value.mean()


def summary_table(long: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"model": m, "eval_set": e, "metric": k, **describe(g.value)}
                         for (m, e, k), g in long.groupby(["model", "eval_set", "metric"], sort=False)])


def plot_errors(long: pd.DataFrame, ea: dict, colors: dict, out: Path) -> None:
    panels = [("fn_rate_", hu_bin_labels(ea["hu_bin_edges"]), "reference HU bin",
               "missed share of reference lung voxels"),
              ("dice_", list(ea["z_regions"]), "z region of the reference lung", "Dice (pooled over region)")]
    sets = list(EVAL_SETS.values())
    fig, axes = plt.subplots(len(sets), len(panels), figsize=(10, 6.4), sharex="col", sharey="col",
                             constrained_layout=True)
    rng = np.random.default_rng(0)  # horizontal jitter only
    for i, es in enumerate(sets):
        for j, (prefix, cats, xlabel, ylabel) in enumerate(panels):
            ax = axes[i, j]
            for k, m in enumerate(MODELS):
                off = (k - (len(MODELS) - 1) / 2) * 0.28
                for x, c in enumerate(cats):
                    v = long[(long.model == m) & (long.eval_set == es) & (long.metric == prefix + c)].value.dropna()
                    if v.empty:
                        continue
                    ax.scatter(x + off + rng.uniform(-0.06, 0.06, len(v)), v, s=12, color=colors[m], alpha=0.55,
                               linewidths=0)
                    ax.hlines(v.median(), x + off - 0.11, x + off + 0.11, color=colors[m], linewidth=2.2,
                              label=m if x == 0 else None)
            ax.set_xticks(range(len(cats)), cats)
            ax.set_title(f"{es} (n={long[long.eval_set == es].patient_id.nunique()})", fontsize=10, loc="left")
            if i == len(sets) - 1:
                ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, title="dots: patients (seed mean); bar: median", title_fontsize=8)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: best available)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ec, tc, ea = cfg["evaluate"], cfg["train"], cfg["error_analysis"]
    paths = cfg["paths"]
    runs_dir = REPO_ROOT / (args.runs_dir or ec["runs_dir"])
    out_dir = paths["results_dir"] / "error_analysis"
    device = torch.device(args.device) if args.device else pick_device()
    if args.threads:
        torch.set_num_threads(args.threads)

    runs = find_runs(runs_dir)
    for r in runs:
        check_run_config(r, cfg)
    models = {r.name: load_run(r, cfg, device) for r in runs}
    print(f"Runs: {list(models)}  device: {device}", flush=True)

    splits = load_splits(paths["splits_csv"], cfg)
    patients = [(s, p) for s in ec["splits"] for p in patients_in(splits, s)]

    surf_rows, hu_rows, reg_rows = [], [], []
    for i, (split, pid) in enumerate(patients, 1):
        d = load_patient(paths["processed_dir"], pid)
        ref, ps, ss = d["mask_full"], d["pixel_spacing"], float(d["slice_spacing"])
        hu = load_reference_ct(cfg, pid, d)
        spacing = (ss, float(ps[0]), float(ps[1]))
        for name, (model, meta) in models.items():
            with torch.no_grad():
                pred = predict_volume(model, d["img"], ref.shape[1:], cfg["intensity"]["hu_clip"], device,
                                      tc["threshold"], batch_size=ec["batch_size"],
                                      context_slices=context_slices(cfg), **grid_geometry(d))
            row, bins, regions = analyse_prediction(pred, ref, hu, d["positions"], spacing, ea)
            key = {"run": name, "model": meta["model"], "seed": meta["seed"], "patient_id": pid,
                   "center": center_of(pid), "split": split}
            surf_rows.append({**key, "pixel_spacing_mm": float(ps[0]), "slice_spacing_mm": ss, **row})
            hu_rows.append(bins.assign(**key))
            reg_rows.append(regions.assign(**key))
        print(f"[{i}/{len(patients)}] {pid} done", flush=True)

    surface = pd.DataFrame(surf_rows)
    hu_df = pd.concat(hu_rows, ignore_index=True)
    reg_df = pd.concat(reg_rows, ignore_index=True)
    hu_df = hu_df[RUN_KEYS + [c for c in hu_df.columns if c not in RUN_KEYS]]
    reg_df = reg_df[RUN_KEYS + [c for c in reg_df.columns if c not in RUN_KEYS]]
    check_complete(surface)
    cross_check_dice(surface, REPO_ROOT / ec["per_patient_csv"])

    out_dir.mkdir(parents=True, exist_ok=True)
    surface.to_csv(out_dir / "surface_metrics.csv", index=False)
    hu_df.to_csv(out_dir / "hu_bins.csv", index=False)
    reg_df.to_csv(out_dir / "z_regions.csv", index=False)

    long = seed_mean_long(add_eval_set(surface), add_eval_set(hu_df), add_eval_set(reg_df))
    summary_table(long).to_csv(out_dir / "summary.csv", index=False)
    paths["figures_dir"].mkdir(parents=True, exist_ok=True)
    plot_errors(long, ea, cfg["summarize"]["colors"], paths["figures_dir"] / "error_analysis.png")
    print(f"Wrote {out_dir} and {paths['figures_dir'] / 'error_analysis.png'}")


def cross_check_dice(surface: pd.DataFrame, per_patient_csv: Path, tol: float = 1e-3) -> None:
    """Dice here must reproduce lctsc.evaluate (tiny differences are possible across devices)."""
    if not per_patient_csv.exists():
        print(f"Note: {per_patient_csv} not found, Dice cross-check skipped")
        return
    ref = pd.read_csv(per_patient_csv)[["run", "patient_id", "dice"]]
    m = surface.merge(ref, on=["run", "patient_id"], suffixes=("", "_evaluate"))
    if len(m) != len(surface):
        raise SystemExit(f"Dice cross-check: {len(surface) - len(m)} (run, patient) rows missing in {per_patient_csv}")
    diff = (m.dice - m.dice_evaluate).abs()
    print(f"Dice cross-check vs evaluate: max |diff| = {diff.max():.2e}")
    if diff.max() > tol:
        raise SystemExit(f"Dice differs from {per_patient_csv} by up to {diff.max():.4f}")


if __name__ == "__main__":
    main()
