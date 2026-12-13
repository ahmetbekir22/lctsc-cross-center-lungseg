"""Stage 3: patient-level split -> splits/splits.csv (deterministic, seed in config)."""
from __future__ import annotations

import argparse

from lctsc.config import load_config
from lctsc.splits import make_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    pids = sorted(f.stem for f in cfg["paths"]["processed_dir"].glob("LCTSC-*.npz"))
    if len(pids) != 36:
        raise SystemExit(f"Expected 36 preprocessed patients, found {len(pids)}")
    df = make_splits(pids, cfg)

    out = cfg["paths"]["splits_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(df.groupby(["split", "center"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
