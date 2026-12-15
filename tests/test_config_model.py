"""Config inheritance and architecture configs."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lctsc.config import REPO_ROOT, deep_merge, load_config
from lctsc.model import build_model

ARCH_CONFIGS = sorted((REPO_ROOT / "configs").glob("arch_*.yaml"))
# Sections that may differ from default.yaml in an architecture experiment; everything else must not.
ALLOWED_DIFF = {"model", "paths", "evaluate", "_config_path"}


def test_deep_merge_nested_and_lists():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 2}
    out = deep_merge(base, {"a": {"y": [3]}, "c": 4})
    assert out == {"a": {"x": 1, "y": [3]}, "b": 2, "c": 4}
    assert base["a"]["y"] == [1, 2]  # base not mutated


def test_base_chain(tmp_path: Path):
    (tmp_path / "b.yaml").write_text("paths: {results_dir: r}\ntrain: {lr: 1, epochs: 5}\n")
    (tmp_path / "c.yaml").write_text("base: b.yaml\ntrain: {lr: 2}\n")
    cfg = load_config(tmp_path / "c.yaml")
    assert cfg["train"] == {"lr": 2, "epochs": 5}
    assert "base" not in cfg


@pytest.mark.parametrize("path", ARCH_CONFIGS, ids=lambda p: p.stem)
def test_arch_config_changes_only_model_and_outputs(path):
    default, cfg = load_config(), load_config(path)
    assert {k for k in default.keys() | cfg.keys() if default.get(k) != cfg.get(k)} <= ALLOWED_DIFF
    assert cfg["model"] != default["model"]
    # model differs only in architecture / encoder / input context; classes never change
    free = ("arch", "encoder", "encoder_weights", "base_channels", "depth", "in_channels", "context_slices")
    assert {k: v for k, v in cfg["model"].items() if k not in free} == \
           {k: v for k, v in default["model"].items() if k not in free}
    # pretrained weights change only where there is no pretrained encoder at all
    if cfg["model"]["arch"] != "CustomUNet":
        assert cfg["model"]["encoder_weights"] == default["model"]["encoder_weights"]
    # outputs never collide with the main study
    for key in ("results_dir", "figures_dir"):
        assert cfg["paths"][key] != default["paths"][key]
    assert cfg["evaluate"]["runs_dir"] != default["evaluate"]["runs_dir"]
    assert cfg["evaluate"]["per_patient_csv"] != default["evaluate"]["per_patient_csv"]


@pytest.mark.parametrize("path", ARCH_CONFIGS, ids=lambda p: p.stem)
def test_arch_builds_and_keeps_resolution(path):
    cfg = load_config(path)
    cfg["model"]["encoder_weights"] = None  # no download in tests
    y = build_model(cfg)(torch.randn(2, cfg["model"]["in_channels"], 256, 256))
    assert y.shape == (2, 1, 256, 256)


def test_unsupported_arch_rejected():
    cfg = load_config()
    cfg["model"]["arch"] = "Linknet"
    with pytest.raises(ValueError):
        build_model(cfg)


def test_inconsistent_context_channels_rejected():
    cfg = load_config()
    cfg["model"]["context_slices"] = 1  # would need in_channels = 3
    with pytest.raises(ValueError):
        build_model(cfg)


def test_custom_unet_refuses_pretrained_encoder():
    cfg = load_config(REPO_ROOT / "configs" / "arch_custom_unet.yaml")
    cfg["model"]["encoder_weights"] = "imagenet"
    with pytest.raises(ValueError):
        build_model(cfg)
