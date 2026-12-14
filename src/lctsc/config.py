"""Config loading. All experiment settings come from a YAML file (default: configs/default.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config. Relative paths under `paths:` are resolved against the repo root.

    A config may start with `base: <file>` (relative to its own folder): the base is loaded first
    and this file only overrides the keys it lists (nested dicts are merged, lists replaced).
    """
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = _read_with_base(path)
    cfg["paths"] = {k: _resolve(v) for k, v in cfg["paths"].items()}
    cfg["_config_path"] = str(path)
    return cfg


def _read_with_base(path: Path, _seen: tuple = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular config base: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base is None:
        return cfg
    return deep_merge(_read_with_base(path.parent / base, _seen + (path,)), cfg)


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def center_of(patient_id: str) -> str:
    """'LCTSC-Train-S2-007' -> 'S2'."""
    center = patient_id.split("-")[2]
    if center not in {"S1", "S2", "S3"}:
        raise ValueError(f"Cannot parse center from patient id {patient_id!r}")
    return center
