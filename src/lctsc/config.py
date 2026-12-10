"""Config loading. All experiment settings come from a YAML file (default: configs/default.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config. Relative paths under `paths:` are resolved against the repo root."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: _resolve(v) for k, v in cfg["paths"].items()}
    cfg["_config_path"] = str(path)
    return cfg


def _resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def center_of(patient_id: str) -> str:
    """'LCTSC-Train-S2-007' -> 'S2'."""
    center = patient_id.split("-")[2]
    if center not in {"S1", "S2", "S3"}:
        raise ValueError(f"Cannot parse center from patient id {patient_id!r}")
    return center
