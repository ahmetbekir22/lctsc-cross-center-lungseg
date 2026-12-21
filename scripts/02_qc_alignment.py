"""Stage 2: visual QC of mask alignment + resampling loss.

1. For one patient per center, overlay the lung contour on CT at ~25/50/75% of the lung z-extent,
   both at original 512 resolution (straight from DICOM) and after resizing (from the npz).
   -> figures/qc_<pid>.png, and all three patients in one compact figure -> figures/qc_overview.png
2. For every patient, Dice between the original mask and the 256 mask upsampled back to the
   original size (nearest, and bilinear+0.5 as done at evaluation). This is the best Dice any
   model trained at 256 could reach. -> results/resampling_dice.csv
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lctsc.config import load_config
from lctsc.dicom_io import find_patient_files, load_ct_volume
from lctsc.masks import lung_mask
from lctsc.metrics import dice

QC_PATIENTS = ["LCTSC-Train-S1-001", "LCTSC-Train-S2-001", "LCTSC-Train-S3-001"]
LEVELS = (0.25, 0.50, 0.75)


def qc_figure(cfg, pid: str) -> None:
    lo, hi = cfg["intensity"]["hu_clip"]
    files = find_patient_files(cfg["paths"]["raw_root"] / pid)
    ct = load_ct_volume(files.ct_files)
    m_full = lung_mask(ct, files.rtstruct_file, cfg["preprocess"]["lung_rois"])
    npz = np.load(cfg["paths"]["processed_dir"] / f"{pid}.npz")
    if not np.array_equal(npz["mask_full"], m_full):
        raise AssertionError(f"{pid}: npz mask differs from freshly rasterized mask")

    lung_z = np.flatnonzero(m_full.any(axis=(1, 2)))
    idxs = [int(lung_z[0] + f * (lung_z[-1] - lung_z[0])) for f in LEVELS]

    fig, axes = plt.subplots(len(idxs), 2, figsize=(9, 4.5 * len(idxs)))
    for row, z in zip(axes, idxs):
        for ax, img, msk, title in (
            (row[0], ct.hu[z], m_full[z], "original 512"),
            (row[1], npz["img"][z], npz["mask"][z], f"resized {npz['img'].shape[-1]}"),
        ):
            ax.imshow(np.clip(img, lo, hi), cmap="gray", vmin=lo, vmax=hi)
            if msk.any():
                ax.contour(msk, levels=[0.5], colors="lime", linewidths=0.8)
            ax.set_title(f"{pid}  slice {z}/{len(ct.hu)}  pos {ct.positions[z]:.1f} mm  [{title}]", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    out = cfg["paths"]["figures_dir"] / f"qc_{pid}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Wrote {out}")


def qc_overview(cfg, margin_px: int = 30) -> None:
    """One row per QC patient (center), one column per lung level; original 512 CT with the lung contour,
    cropped to the lung bounding box (+ margin) so the contour is visible at report size."""
    lo, hi = cfg["intensity"]["hu_clip"]
    fig, axes = plt.subplots(len(QC_PATIENTS), len(LEVELS), figsize=(2.3 * len(LEVELS), 2.0 * len(QC_PATIENTS)))
    for row, pid in zip(axes, QC_PATIENTS):
        files = find_patient_files(cfg["paths"]["raw_root"] / pid)
        ct = load_ct_volume(files.ct_files)
        m = lung_mask(ct, files.rtstruct_file, cfg["preprocess"]["lung_rois"])
        lung_z = np.flatnonzero(m.any(axis=(1, 2)))
        ys, xs = np.nonzero(m.any(axis=0))
        y0, y1 = max(ys.min() - margin_px, 0), min(ys.max() + margin_px, m.shape[1])
        x0, x1 = max(xs.min() - margin_px, 0), min(xs.max() + margin_px, m.shape[2])
        for ax, f in zip(row, LEVELS):
            z = int(lung_z[0] + f * (lung_z[-1] - lung_z[0]))
            ax.imshow(np.clip(ct.hu[z, y0:y1, x0:x1], lo, hi), cmap="gray", vmin=lo, vmax=hi)
            ax.contour(m[z, y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=0.6)
            ax.set_title(f"{pid.split('-', 2)[2]}  {int(f * 100)} % of lung z-extent", fontsize=7)
            ax.axis("off")
    fig.tight_layout(pad=0.3)
    out = cfg["paths"]["figures_dir"] / "qc_overview.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


def resampling_dice(cfg) -> pd.DataFrame:
    rows = []
    for f in sorted(cfg["paths"]["processed_dir"].glob("LCTSC-*.npz")):
        d = np.load(f)
        full, small = d["mask_full"], d["mask"]
        h, w = full.shape[1:]
        near = np.stack([cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST) for s in small])
        bil = np.stack([cv2.resize(s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for s in small]) > 0.5
        rows.append({"patient_id": f.stem, "center": f.stem.split("-")[2],
                     "dice_nearest": dice(near, full), "dice_bilinear": dice(bil, full)})
    df = pd.DataFrame(rows)
    out = cfg["paths"]["results_dir"] / "resampling_dice.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(df.groupby("center")[["dice_nearest", "dice_bilinear"]].describe().round(4).T.to_string())
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for pid in QC_PATIENTS:
        qc_figure(cfg, pid)
    qc_overview(cfg)
    resampling_dice(cfg)


if __name__ == "__main__":
    main()
