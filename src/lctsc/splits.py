"""Patient-level splits. Source centers -> train/val/test; external centers -> external_test only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import center_of

SPLITS = ("train", "val", "test", "external_test")


def make_splits(patient_ids: list[str], cfg: dict) -> pd.DataFrame:
    sc = cfg["split"]
    rng = np.random.default_rng(sc["seed"])
    rows = []
    for center in sc["source_centers"]:
        pids = sorted(p for p in patient_ids if center_of(p) == center)
        need = sum(sc["per_center"].values())
        if len(pids) != need:
            raise ValueError(f"{center}: {len(pids)} patients, split needs {need}")
        pids = [pids[i] for i in rng.permutation(len(pids))]
        start = 0
        for split in ("train", "val", "test"):
            n = sc["per_center"][split]
            rows += [{"patient_id": p, "center": center, "split": split} for p in pids[start:start + n]]
            start += n
    for center in sc["external_centers"]:
        rows += [{"patient_id": p, "center": center, "split": "external_test"}
                 for p in sorted(p for p in patient_ids if center_of(p) == center)]
    df = pd.DataFrame(rows).sort_values(["split", "patient_id"]).reset_index(drop=True)
    validate_splits(df, cfg)
    return df


def validate_splits(df: pd.DataFrame, cfg: dict) -> None:
    if df.patient_id.duplicated().any():
        raise AssertionError(f"Patients in more than one split: {df[df.patient_id.duplicated()].patient_id.tolist()}")
    ext = set(cfg["split"]["external_centers"])
    leaked = df[df.center.isin(ext) & (df.split != "external_test")]
    if len(leaked):
        raise AssertionError(f"External-center patients outside external_test: {leaked.patient_id.tolist()}")
    if (df[~df.center.isin(ext)].split == "external_test").any():
        raise AssertionError("Source-center patient in external_test")


def load_splits(path: Path, cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_splits(df, cfg)
    return df


def patients_in(df: pd.DataFrame, split: str) -> list[str]:
    if split not in SPLITS:
        raise ValueError(split)
    return sorted(df.loc[df.split == split, "patient_id"])
