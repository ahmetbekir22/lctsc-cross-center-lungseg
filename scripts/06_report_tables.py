"""Tables for the report: every number in report/report.md comes from these files.

Usage: python scripts/06_report_tables.py
Reads the per-experiment results (seed-mean paired tables) and writes results/report/:
  architectures.csv  per architecture: internal / S3 median Dice of A and B, S3 gap, B - A on S3 with
                     bootstrap 95 % and 90 % CI of the mean, equivalence (90 % CI inside +-margin)
  vs_unet2d.csv      model A of each architecture minus model A of the main 2D U-Net, paired, on S3
  rank_agreement.csv Spearman correlation of per-patient S3 Dice (model A) between architectures
  regions.csv        S3, model A: median Dice per z region, HD95, ASSD per architecture
Bootstrap: patients resampled, scale_experiment.bootstrap_n / bootstrap_seed from the config.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lctsc.config import REPO_ROOT, load_config
from lctsc.scale_compare import bootstrap_means

ARCHS = {  # label: config
    "U-Net R18 2D (main)": "configs/default.yaml",
    "DeepLabV3+ R18": "configs/arch_deeplabv3plus.yaml",
    "U-Net MiT-b0": "configs/arch_unet_mitb0.yaml",
    "U-Net R18 2.5D": "configs/arch_unet_r18_2p5d.yaml",
    "Custom U-Net (scratch)": "configs/arch_custom_unet.yaml",
}
S3, INTERNAL = "external_S3", "internal_test_S1S2"


def ci(d: np.ndarray, n: int, seed: int) -> dict:
    boot = bootstrap_means(d, n=n, seed=seed)[:, 0]
    lo95, hi95 = np.percentile(boot, [2.5, 97.5])
    lo90, hi90 = np.percentile(boot, [5, 95])
    return {"mean": d.mean(), "median": np.median(d), "ci95_low": lo95, "ci95_high": hi95,
            "ci90_low": lo90, "ci90_high": hi90, "n_improved": int((d > 0).sum()), "n_worsened": int((d < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    base = load_config(args.config)
    sc = base["scale_experiment"]
    n, seed, margin = sc["bootstrap_n"], sc["bootstrap_seed"], sc["margin"]
    out = REPO_ROOT / "results" / "report"
    out.mkdir(parents=True, exist_ok=True)

    paired, regions = {}, []
    for label, path in ARCHS.items():
        res = load_config(REPO_ROOT / path)["paths"]["results_dir"]
        paired[label] = pd.read_csv(res / "paired_delta.csv")
        s = pd.read_csv(res / "error_analysis" / "summary.csv")
        s = s[(s.model == "A_baseline") & (s.eval_set == S3)].set_index("metric")["median"]
        regions.append({"architecture": label, **{m: s[m] for m in
                        ("dice", "dice_base", "dice_middle", "dice_apex", "hd_mm", "assd_mm")}})

    rows = []
    for label, p in paired.items():
        s3, it = p[p.eval_set == S3], p[p.eval_set == INTERNAL]
        c = ci(s3.delta.to_numpy(), n, seed)
        rows.append({"architecture": label, "n_s3": len(s3), "n_internal": len(it),
                     "internal_median_A": it.dice_A.median(), "internal_median_B": it.dice_B.median(),
                     "s3_median_A": s3.dice_A.median(), "s3_median_B": s3.dice_B.median(),
                     "gap_median_A": it.dice_A.median() - s3.dice_A.median(),
                     **{f"s3_BminusA_{k}": v for k, v in c.items()},
                     "s3_BminusA_equivalent": bool(-margin < c["ci90_low"] and c["ci90_high"] < margin),
                     "internal_BminusA_mean": it.delta.mean()})
    pd.DataFrame(rows).to_csv(out / "architectures.csv", index=False)

    ref = paired["U-Net R18 2D (main)"].set_index(["eval_set", "patient_id"]).dice_A
    vs = []
    for label, p in paired.items():
        if label.endswith("(main)"):
            continue
        for e in (S3, INTERNAL):
            d = (p.set_index(["eval_set", "patient_id"]).dice_A - ref).xs(e).dropna().to_numpy()
            vs.append({"architecture": label, "eval_set": e, "n": len(d), **ci(d, n, seed)})
    pd.DataFrame(vs).to_csv(out / "vs_unet2d.csv", index=False)

    s3a = pd.DataFrame({k: p[p.eval_set == S3].set_index("patient_id").dice_A for k, p in paired.items()})
    rank = [{"a": a, "b": b, "spearman_rho": spearmanr(s3a[a], s3a[b]).statistic}
            for i, a in enumerate(s3a) for b in list(s3a)[i + 1:]]
    pd.DataFrame(rank).to_csv(out / "rank_agreement.csv", index=False)
    pd.DataFrame(regions).to_csv(out / "regions.csv", index=False)

    with pd.option_context("display.width", 250, "display.precision", 4, "display.max_columns", 30):
        for f in ("architectures", "vs_unet2d", "rank_agreement", "regions"):
            print(f"== {f}\n{pd.read_csv(out / f'{f}.csv').to_string(index=False)}\n")


if __name__ == "__main__":
    main()
