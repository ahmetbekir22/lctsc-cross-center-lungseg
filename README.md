# Cross-center lung segmentation on LCTSC

**Question.** A 2D lung segmentation model is trained on centers S1 + S2 of the LCTSC training set.
How well does it generalize to the unseen center S3? Does simple random intensity augmentation
(`HU' = HU·s + b`) narrow that gap without hurting performance on the seen centers?

Two models are compared. They differ **only** in the training-time augmentation flag:

| Model | `--aug` | Training input |
|---|---|---|
| A (baseline) | `none` | HU → clip [−1000, 400] → [0, 1] |
| B (intensity) | `intensity` | with p = 0.8: `HU·s + b`, s ~ U(0.9, 1.1), b ~ U(−50, 50) HU, then the same clip/scale |

Each model is trained with 3 seeds (0, 1, 2). All settings are in [`configs/default.yaml`](configs/default.yaml).
S3 is never used for any decision (hyperparameters, augmentation range, epoch selection, threshold).
It is evaluated once, after all training has finished.

## Data and splits

- LCTSC-Train (36 patients, 12 per center, CT + RTSTRUCT), Hugging Face mirror `MedOtter/LCTSC`,
  pinned to revision `bf4e9b1`.
- Target: `Lung_L ∪ Lung_R`, one foreground class. ROIs are matched by name.
- Patient-level split, fixed seed: [`splits/splits.csv`](splits/splits.csv).
  - S1 and S2: 8 train, 2 val and 2 internal test patients each.
  - S3: all 12 patients are the external test set.
- Known confounder: S3 pixel spacing is mostly 1.17–1.37 mm, while S1/S2 are all 0.977 mm.
  After the plain 512→256 resize, S3 anatomy looks 20–40 % smaller. This is a geometric shift
  that intensity augmentation cannot address. Results are therefore also reported separately for
  the S3 patients at 0.977 mm (`results/s3_spacing_subgroup.csv`).

## Setup

Python 3.11.7. GPU optional (CUDA or Apple MPS).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # direct dependencies, exact versions
.venv/bin/pip install -e .                     # the lctsc package (src/lctsc)
.venv/bin/python -m pytest                     # unit tests, no data needed
```

[`requirements.lock.txt`](requirements.lock.txt) holds the full pinned environment.

## Run

```bash
.venv/bin/python scripts/00_download.py        # DICOM -> lctsc_data/train (pinned revision)
.venv/bin/python scripts/01_preprocess.py      # -> data/processed/<pid>.npz, results/data_manifest.csv
.venv/bin/python scripts/02_qc_alignment.py    # -> figures/qc_*.png, results/resampling_dice.csv
.venv/bin/python scripts/03_make_splits.py     # -> splits/splits.csv (already committed)
bash scripts/04_run_all.sh                     # train 2 models x 3 seeds, evaluate, summarize
```

`04_run_all.sh` behaviour:
- It can be resumed. Finished runs are skipped; an interrupted run restarts from epoch 1.
- Seeds are interleaved (A_s0, B_s0, A_s1, …), so a stopped job still leaves complete pairs.
- Logs go to `runs/logs/`.
- Use `PY=python` for another environment (e.g. Colab).
- Use `CONFIG=<yaml>` for another config, e.g. a 1-epoch pipeline test.

On an Apple M-series laptop (MPS) one epoch takes about 80 s, so all 6 runs take about 5.5 h.
On macOS the script keeps the machine awake (`caffeinate`). The lid must stay open and the
machine should be on power.

Single steps:

```bash
python -m lctsc.train --aug none --seed 0          # one run -> runs/A_baseline_s0/
python -m lctsc.train --aug none --seed 0 --overfit LCTSC-Train-S1-001 --epochs 15   # sanity check -> runs_smoke/
python -m lctsc.evaluate                           # -> results/per_patient_dice.csv
python -m lctsc.summarize                          # -> results/*.csv, figures/*.png
```

## Evaluation

- Every slice of every test volume is predicted. No slice is selected using the reference mask.
- Sigmoid logits are upsampled 256 → 512 (bilinear) and thresholded at 0.5.
- Volumetric Dice is computed per patient against the original 512 × 512 reference mask.
- The resampling ceiling (mask 512 → 256 → 512) is Dice ≈ 0.985 in every center
  (`results/resampling_dice.csv`).
- Checkpoint selection: the epoch with the best mean val Dice (S1 + S2 val patients only).

| Output | Content |
|---|---|
| `results/per_patient_dice.csv` | one row per run × patient: Dice, reference / predicted lung volume (ml), spacing |
| `results/summary_dice.csv` | n, median, IQR, mean, min, max per model × {internal test, S3}; per-patient Dice averaged over seeds first (n = patients) |
| `results/summary_dice_by_seed.csv` | the same, per seed |
| `results/paired_delta.csv` | per patient: Dice A, Dice B, Δ = B − A (seed mean and per seed) |
| `results/paired_delta_summary.csv` | median Δ, IQR, number improved / worsened, number with the same sign in all seeds, Wilcoxon signed-rank p (descriptive, n is small) |
| `results/s3_spacing_subgroup.csv` | S3 at 0.977 mm vs larger spacing (descriptive) |
| `figures/val_curves.png`, `dice_paired.png`, `s3_examples.png` | val curves, paired per-patient Dice, S3 patients with the largest and smallest Δ |

## Extension study (pre-registered follow-up)

After the main study, a follow-up asks where the remaining S3 gap comes from and whether the
main result holds beyond one architecture. Its hypotheses, designs and analysis rules
(equivalence margin, primary vs exploratory tests) were fixed in
[`docs/extension_plan.md`](docs/extension_plan.md) and committed **before** any extension run.

| Part | Content |
|---|---|
| E1 | the same A/B comparison with DeepLabV3+ (ResNet18) and U-Net with a transformer encoder (MiT-b0) |
| E2 | error analysis (errors by HU and z position, HD95, ASSD) |
| E3 | training-free interventions (seed ensemble, AdaBN on unlabeled S3 CTs, connected components) |
| E4 | in-plane scale: spacing normalization vs random zoom augmentation |
| E5 | leave-one-center-out (optional) |
| E6 | 2.5D input: U-Net R18 with neighbouring slices as channels (amendment 1, exploratory) |
| E7 | custom U-Net written in this repo, trained from scratch (amendment 1, exploratory) |
| E8 | synthetic intensity stress test of A and B (amendment 1, exploratory) |
| E9 | HU calibration across centers: air, fat, lung (amendment 1, exploratory) |

Each experiment has its own config, which inherits `default.yaml` and changes only what the
experiment is about. Each also has its own `runs/<exp>/`, `results/<exp>/` and `figures/<exp>/` folders:

```bash
CONFIG=configs/arch_deeplabv3plus.yaml bash scripts/04_run_all.sh
CONFIG=configs/arch_unet_mitb0.yaml    bash scripts/04_run_all.sh
CONFIG=configs/arch_unet_r18_2p5d.yaml bash scripts/04_run_all.sh   # E6
CONFIG=configs/arch_custom_unet.yaml   bash scripts/04_run_all.sh   # E7
```

Error analysis (E2) runs on finished runs. It reads the original CT from DICOM, so `lctsc_data/` must be present.
It writes `results/<exp>/error_analysis/` and `figures/<exp>/error_analysis.png`:

```bash
python -m lctsc.error_analysis                                        # main study (U-Net)
python -m lctsc.error_analysis --config configs/arch_unet_mitb0.yaml  # an E1 architecture
python -m lctsc.error_analysis --device cpu --threads 4               # while a training uses the GPU
```

Intensity stress test (E8) and HU calibration across centers (E9), both without training:

```bash
python -m lctsc.stress_test        # results/stress_test/, figures/stress_test.png
python -m lctsc.hu_calibration     # results/hu_calibration/, figures/hu_calibration.png (needs lctsc_data/)
```

In-plane scale (E4): spacing normalization (C, and E = C + intensity aug) against random zoom
augmentation (D). Because every S1/S2 patient already has the target spacing, C and E are the
main-study A and B checkpoints evaluated on spacing-normalized inputs (see the plan's Deviations);
only D is trained:

```bash
bash scripts/05_run_scale.sh       # preprocess -> train D x 3 seeds -> evaluate C/D/E -> H7-H9
                                   # results/scale/, figures/scale/scale_deltas.png
```

Report tables (every number in `report/report.tex`) and the report PDF:

```bash
python scripts/06_report_tables.py   # results/report/
cd report && pdflatex report.tex && pdflatex report.tex   # needs figures/ from the pipeline
```

## Reproducibility notes

Each run stores the following in `runs/<name>/`:
- the exact config,
- train/val patient IDs,
- device, torch and Python versions,
- the git commit and whether the working tree had uncommitted changes (`git_dirty`).

`evaluate` refuses to run on any of these runs:
- runs whose experiment settings differ from the current config,
- smoke runs, i.e. runs with a different number of epochs.

Seeds fix data order and weight initialization. GPU kernels (CUDA/MPS) are not fully
deterministic, so a re-run can differ slightly; this is why 3 seeds are reported.

Patient data (`lctsc_data/`, `data/`), checkpoints (`runs/`) and image figures (`figures/`) are not committed.

## Layout

```
configs/default.yaml   all settings (main study); configs/arch_*.yaml: extension configs
docs/                  extension_plan.md (pre-registration)
src/lctsc/             dicom_io, masks, preprocess, splits, data, model, train, evaluate, summarize
scripts/               00_download … 04_run_all.sh
splits/ results/       committed CSVs
tests/                 unit tests
```
