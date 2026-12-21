"""Stage 1: DICOM -> data/processed/<pid>.npz + results/data_manifest.csv.

Usage: python scripts/01_preprocess.py [--config configs/default.yaml] [--workers 4] [--only PID ...]

With configs/scale_spacing.yaml (extension E4, preprocess.target_spacing_mm set) the in-plane spacing is
normalized before the resize and the output goes to that config's processed_dir and results_dir.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from lctsc.config import load_config
from lctsc.preprocess import process_patient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="process only these patient ids (debugging)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_root, out_dir = cfg["paths"]["raw_root"], cfg["paths"]["processed_dir"]
    pc = cfg["preprocess"]
    size, rois = pc["image_size"], pc["lung_rois"]
    spacing = ({k: pc[k] for k in ("target_spacing_mm", "canvas_size", "pad_hu")}
               if pc.get("target_spacing_mm") is not None else None)

    patients = sorted(p for p in raw_root.iterdir() if p.is_dir() and p.name.startswith("LCTSC-"))
    if args.only:
        patients = [p for p in patients if p.name in set(args.only)]
    elif len(patients) != 36:
        raise SystemExit(f"Expected 36 patient folders, found {len(patients)}")

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process_patient, p, out_dir, size, rois, spacing): p.name for p in patients}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="preprocess"):
            rows.append(fut.result())

    df = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    if not args.only:
        out = cfg["paths"]["results_dir"] / "data_manifest.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {out}")

    summary = df.groupby("center").agg(
        n=("patient_id", "size"),
        slices=("n_slices", "sum"),
        hu_min=("hu_min", "min"),
        hu_max=("hu_max", "max"),
        slice_mm=("slice_spacing_mm", lambda s: sorted(set(s))),
        lung_ml_median=("lung_volume_ml", "median"),
        lung_hu_median=("lung_hu_median", "median"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
