"""Stage 0: download LCTSC-Train (DICOM) from the pinned Hugging Face revision -> lctsc_data/train.

Usage: python scripts/00_download.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from lctsc.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc = cfg["download"]
    local_dir = cfg["paths"]["raw_root"].parent  # raw_root = <local_dir>/train
    snapshot_download(repo_id=dc["hf_repo"], repo_type="dataset", revision=dc["hf_revision"],
                      allow_patterns=dc["pattern"], local_dir=str(local_dir))
    n = len([p for p in cfg["paths"]["raw_root"].iterdir() if p.is_dir()])
    print(f"Downloaded {dc['hf_repo']}@{dc['hf_revision'][:7]} -> {cfg['paths']['raw_root']} ({n} patients)")
    if n != 36:
        raise SystemExit(f"Expected 36 patients, found {n}")


if __name__ == "__main__":
    main()
