"""Tests for the summary statistics (synthetic per-patient Dice, no data or checkpoints needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lctsc.evaluate import volume_ml
from lctsc.summarize import (add_eval_set, check_complete, delta_summary, paired_deltas,
                             spacing_subgroup, summary_tables)

SAME = 0.9765625


def fake_results(seeds=(0, 1, 2)) -> pd.DataFrame:
    """B = A + 0.01 on every S3 patient, B = A on internal test; A differs per seed."""
    rows = []
    patients = [(f"LCTSC-Train-S1-00{i}", "test", SAME) for i in (1, 2)] + \
               [(f"LCTSC-Train-S3-00{i}", "external_test", SAME if i == 1 else 1.27) for i in (1, 2, 3)]
    for seed in seeds:
        for k, (pid, split, ps) in enumerate(patients):
            a = 0.90 + 0.01 * k + 0.001 * seed
            for model, d in (("A_baseline", a), ("B_intensity", a + (0.01 if split == "external_test" else 0))):
                rows.append({"run": f"{model}_s{seed}", "model": model, "seed": seed, "patient_id": pid,
                             "center": pid.split("-")[2], "split": split, "pixel_spacing_mm": ps, "dice": d})
    return add_eval_set(pd.DataFrame(rows))


def test_paired_deltas_and_summary():
    df = fake_results()
    check_complete(df)
    paired = paired_deltas(df)
    assert len(paired) == 5
    s3 = paired[paired.eval_set == "external_S3"]
    np.testing.assert_allclose(s3.delta, 0.01)
    assert s3.seeds_agree_sign.all()
    ds = delta_summary(paired).set_index("eval_set")
    assert ds.loc["external_S3", "n_improved"] == 3 and ds.loc["external_S3", "n_worsened"] == 0
    assert ds.loc["internal_test_S1S2", "delta_median"] == pytest.approx(0)
    assert np.isnan(ds.loc["internal_test_S1S2", "wilcoxon_p"])


def test_summary_n_is_patients_not_runs():
    pooled, by_seed = summary_tables(fake_results())
    p = pooled.set_index(["model", "eval_set"])
    assert p.loc[("A_baseline", "external_S3"), "n"] == 3
    assert len(by_seed) == 2 * 2 * 3


def test_spacing_subgroup():
    sub = spacing_subgroup(paired_deltas(fake_results()), SAME).set_index("scale_group")
    assert sub.loc["same_as_S1S2", "n"] == 1 and sub.loc["larger_spacing", "n"] == 2


def test_check_complete_rejects_unpaired_seeds():
    df = fake_results()
    df = df[~((df.model == "B_intensity") & (df.seed == 2))]
    with pytest.raises(SystemExit):
        check_complete(df)


def test_volume_ml():
    m = np.ones((10, 10, 10), dtype=np.uint8)
    assert volume_ml(m, (1.0, 1.0), 10.0) == pytest.approx(10.0)
