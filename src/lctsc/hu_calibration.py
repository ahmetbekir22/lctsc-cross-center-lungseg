"""Extension E9: is there an intensity (calibration) shift between centers? (docs/extension_plan.md)

Usage:
  python -m lctsc.hu_calibration

Per patient, on the ORIGINAL CT (DICOM, 512 x 512), three values that need no manual labels except the
already available lung contour:
  - air_hu:  median HU of air outside the body and inside the field of view,
  - fat_hu:  HU of the subcutaneous/visceral fat peak (smoothed histogram mode inside the body),
  - lung_hu: median HU inside the reference lung mask (biology and protocol, not calibration).
If air and fat agree across centers while lung HU differs, the centers are calibrated alike and the
lung difference comes from inspiration depth, 4DCT averaging, atelectasis or cohort, not from the scanner.

All 36 labelled patients are measured. Nothing here is used for any training or model decision.
Outputs: <results_dir>/hu_calibration/{per_patient.csv, per_center.csv}, <figures_dir>/hu_calibration.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from .config import center_of, load_config  # noqa: E402
from .data import load_patient  # noqa: E402
from .error_analysis import load_reference_ct  # noqa: E402
from .summarize import _style, describe  # noqa: E402

TISSUES = ("air_hu", "fat_hu", "lung_hu")
CENTER_COLORS = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894"}


def body_mask(hu: np.ndarray, threshold: float) -> np.ndarray:
    """Largest 3D connected component above threshold, holes filled slice by slice
    (a 3D fill would leak through the open top and bottom of the volume)."""
    lab, n = ndimage.label(hu > threshold)
    if n == 0:
        raise ValueError("No voxel above the body threshold")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    body = lab == sizes.argmax()
    return np.stack([ndimage.binary_fill_holes(s) for s in body])


def air_outside_body(hu: np.ndarray, body: np.ndarray, threshold: float, padding_below: float) -> float:
    """Median HU outside the body, below the body threshold (couch and other objects excluded) and
    above the padding value (outside the field of view)."""
    v = hu[~body & (hu < threshold) & (hu >= padding_below)]
    return float(np.median(v)) if v.size else float("nan")


def fat_peak(hu: np.ndarray, body: np.ndarray, window, smooth_hu: float) -> float:
    """Highest local maximum of the smoothed 1-HU histogram of body voxels that lies strictly inside
    the fat window. The histogram spans the window +/- 100 HU, so a rising soft-tissue flank at the
    window edge is never mistaken for a peak. NaN if there is no peak inside the window."""
    lo, hi = window
    pad = 100
    v = hu[body & (hu >= lo - pad) & (hu <= hi + pad)]
    if v.size == 0:
        return float("nan")
    centers = np.arange(lo - pad, hi + pad + 1)
    hist, _ = np.histogram(v, bins=np.append(centers, centers[-1] + 1) - 0.5)
    hist = ndimage.gaussian_filter1d(hist.astype(float), smooth_hu)
    peaks, _ = find_peaks(hist)
    peaks = peaks[(centers[peaks] > lo) & (centers[peaks] < hi)]
    return float(centers[peaks[hist[peaks].argmax()]]) if len(peaks) else float("nan")


def measure(hu: np.ndarray, lung: np.ndarray, hc: dict) -> dict:
    body = body_mask(hu, hc["body_threshold_hu"])
    return {"air_hu": air_outside_body(hu, body, hc["body_threshold_hu"], hc["padding_below_hu"]),
            "fat_hu": fat_peak(hu, body, hc["fat_window_hu"], hc["fat_smooth_hu"]),
            "lung_hu": float(np.median(hu[lung.astype(bool)])),
            "body_fraction": float(body.mean())}


def per_center(df: pd.DataFrame, agree_within: float) -> pd.DataFrame:
    rows = [{"tissue": t, "center": c, **describe(g[t])} for t in TISSUES for c, g in df.groupby("center")]
    out = pd.DataFrame(rows)
    spread = out.groupby("tissue")["median"].agg(lambda m: m.max() - m.min()).rename("center_median_range")
    out = out.merge(spread, on="tissue")
    out["agree_within_hu"] = agree_within
    out["centers_agree"] = out.center_median_range <= agree_within
    return out


def plot(df: pd.DataFrame, out) -> None:
    titles = {"air_hu": "air outside body", "fat_hu": "fat peak", "lung_hu": "lung (reference mask)"}
    fig, axes = plt.subplots(1, len(TISSUES), figsize=(10, 3.4), constrained_layout=True)
    rng = np.random.default_rng(0)  # horizontal jitter only
    centers = sorted(df.center.unique())
    for ax, t in zip(axes, TISSUES):
        for i, c in enumerate(centers):
            v = df.loc[df.center == c, t].dropna()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=CENTER_COLORS.get(c, "#666666"),
                       alpha=0.7, linewidths=0)
            ax.hlines(v.median(), i - 0.25, i + 0.25, color="#333333", linewidth=1.8)
        ax.set_xticks(range(len(centers)), centers)
        ax.set_title(titles[t], fontsize=10, loc="left")
        ax.set_ylabel("HU")
        _style(ax)
    fig.suptitle("Reference-tissue HU per center (dots: patients; bar: center median)", x=0.01, ha="left",
                 fontsize=10)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    hc, paths = cfg["hu_calibration"], cfg["paths"]

    pids = sorted(p.stem for p in paths["processed_dir"].glob("LCTSC-*.npz"))
    rows = []
    for i, pid in enumerate(pids, 1):
        d = load_patient(paths["processed_dir"], pid)
        hu = load_reference_ct(cfg, pid, d)
        rows.append({"patient_id": pid, "center": center_of(pid), "pixel_spacing_mm": float(d["pixel_spacing"][0]),
                     **measure(hu, d["mask_full"], hc)})
        print(f"[{i}/{len(pids)}] {pid} air {rows[-1]['air_hu']:.0f} fat {rows[-1]['fat_hu']:.0f} "
              f"lung {rows[-1]['lung_hu']:.0f}", flush=True)

    df = pd.DataFrame(rows)
    out_dir = paths["results_dir"] / "hu_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_patient.csv", index=False)
    per_center(df, hc["agree_within_hu"]).to_csv(out_dir / "per_center.csv", index=False)
    paths["figures_dir"].mkdir(parents=True, exist_ok=True)
    plot(df, paths["figures_dir"] / "hu_calibration.png")
    print(f"Wrote {out_dir} and {paths['figures_dir'] / 'hu_calibration.png'}")


if __name__ == "__main__":
    main()
