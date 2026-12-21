# Extension study: pre-registered plan

Written 2026-12-15, **before** any extension experiment was run. The commit that adds this file
fixes the hypotheses, designs and analysis rules below. Any later change is logged under
[Deviations](#deviations) with date and reason.

## What was already known when this plan was written

- The main study is finished. Results are in `results/*.csv` (commit before this file).
  - Model: U-Net + ResNet18, 2 models (A baseline, B intensity aug) × 3 seeds.
  - Internal test (S1+S2, n = 4): median Dice 0.979 (A) and 0.979 (B).
  - S3 (n = 12): median Dice 0.968 (A) and 0.968 (B).
  - S3 paired B − A: mean −0.0004, bootstrap 95 % CI [−0.0010, 0.0002]. 3 patients improved,
    9 worsened. No patient had the same sign in all 3 seeds.
- Seen in the S3 results (post hoc, n = 12): S3 Dice correlates with median lung HU
  (Spearman ρ = −0.75) and weakly with pixel spacing (ρ = −0.35).
- Acquisition metadata of all centers is known from `results/data_manifest.csv`, including the S3
  pixel spacings (1.17–1.37 mm for 9 patients, 0.977 mm for 3).
- LCTSC test_offsite / test_online (8 S3 CTs, HF revision `bf4e9b1`) contain CT only, no RTSTRUCT.
  They have no labels and can only be used as unlabeled data.

Because the S3 results were seen, every extension below is a **follow-up** study. Its hypotheses
are written here before running it, so that the follow-up can be judged on what it predicted.

## Rules shared by all extensions

1. Same training protocol as the main study unless the experiment is about that protocol:
   - same split (`splits/splits.csv`), preprocessing, loss, optimizer, LR 3e-4, batch 16,
   - 40 epochs, cosine schedule, best epoch by S1+S2 val Dice, threshold 0.5, seeds {0, 1, 2}.
   - Early stopping is **not** used, so results stay comparable with the main study.
2. S3 labels are never used for any decision. Hyperparameters, ranges and rules are fixed in this
   file or chosen on S1+S2 val only.
3. Each extension has its own config (`configs/*.yaml`, inheriting `default.yaml`) and its own
   `runs/<experiment>/` and `results/<experiment>/` folders. All runs are trained on a committed tree
   (`git_dirty: false`).

## Statistics (all extensions)

- **Unit of analysis:** the patient. Per-patient Dice is averaged over the 3 seeds first.
- **Primary metric:** volumetric Dice at 512 × 512 against the original reference mask (as in the main study).
- **Secondary metrics:** HD95 and ASSD in mm, from the reference and predicted surfaces at 512 × 512
  using the true pixel and slice spacing.
- **Paired comparisons** (same patients, two models):
  - mean and median delta, with patient-level bootstrap 95 % CI (10 000 resamples, seed 0),
  - number of patients improved / worsened,
  - number of patients whose delta has the same sign in all seeds,
  - Wilcoxon signed-rank p (descriptive).
- **Equivalence margin:** ±0.005 Dice, fixed now. Two models are called *equivalent* on S3 if the
  90 % bootstrap CI of the mean paired delta lies inside [−0.005, +0.005] (TOST at α = 0.05).
  They are called *different* if the 95 % CI excludes 0.
- **Confirmatory vs exploratory:** only the hypotheses marked **(primary)** are confirmatory.
  Everything else is exploratory and is reported as such. With n = 12, no correction for
  multiple testing would make many tests convincing, so their number is kept small instead.

## E1: Architectures

Question: is the main result (small S3 gap, no effect of intensity augmentation) specific to the
U-Net + ResNet18?

| Experiment | Config | Model | Type |
|---|---|---|---|
| main | `default.yaml` | U-Net + ResNet18 | CNN, local features |
| E1a | `arch_deeplabv3plus.yaml` | DeepLabV3+ + ResNet18 | CNN, multi-scale context (ASPP) |
| E1b | `arch_unet_mitb0.yaml` | U-Net + MiT-b0 | Transformer encoder (as in SegFormer) |

All encoders are ImageNet-pretrained. Each architecture is trained as A and B × 3 seeds,
with no per-architecture tuning.

Hypotheses:
- **H1 (primary).** For each new architecture, B and A are equivalent on S3 (margin ±0.005),
  i.e. the null effect of intensity augmentation does not depend on the architecture.
- **H2 (exploratory).** The architectures differ in S3 Dice (A models, paired by patient).
  Direction expected from the literature: the transformer encoder and multi-scale context are
  more robust to shift than U-Net + ResNet18. This is stated as an expectation, not a claim.
- **H3 (exploratory).** The S3 patients with the lowest Dice are the same across architectures
  (Spearman correlation of per-patient Dice between architectures > 0.7). If so, the difficulty
  lies in the patients and data, not in one model.

## E2: Error analysis (no training)

Descriptive analysis of the existing and E1 models on internal test and S3:
- false-negative and false-positive voxels by reference-image HU bin
  (< −900, −900…−700, −700…−500, > −500 HU),
- per-slice Dice along z, by relative position in the lung (apex / middle / base thirds),
- HD95 and ASSD.

- **H4 (exploratory).** On S3, a larger share of false negatives lies in dense lung tissue
  (> −700 HU) than on the internal test set.

## E3: Training-free interventions on S3

Applied to the existing checkpoints and the E1 checkpoints:
1. **Seed ensemble:** mean of the sigmoid probabilities of the 3 seeds, then threshold 0.5.
2. **AdaBN:** BatchNorm running statistics are re-estimated on unlabeled S3 CT slices from
   LCTSC test_offsite + test_online (8 patients, no labels). Evaluation stays on the 12 labeled
   S3 training patients, which are **not** used for adaptation. Only BN statistics change; no
   weight is trained. For U-Net + MiT-b0 only the decoder has BatchNorm (the encoder uses
   LayerNorm), so AdaBN adapts the decoder only; this is reported separately.
3. **Largest connected components:** keep the 2 largest 3D components of the prediction.
   It is adopted only if it does not lower the mean S1+S2 val Dice; that decision uses val only.

- **H5 (primary).** AdaBN improves U-Net + ResNet18 (model A) on S3: the 95 % CI of the mean
  paired delta (AdaBN − A) excludes 0 and is positive. If the S3 gap were due to global
  image-statistics shift, AdaBN should reduce it.
- **H6 (exploratory).** The seed ensemble is at least as good as the mean single seed on S3.

## E4: Geometry (scale) experiment

Question: does the in-plane scale difference (S3 anatomy appears 20–40 % smaller after the plain
512→256 resize) explain part of the S3 gap, and can augmentation replace explicit normalization?

| Model | In-plane scale | Augmentation |
|---|---|---|
| A (exists) | plain resize | none |
| C | resample to 0.9765625 mm/pixel, then center crop/pad to 512 × 512, then resize to 256 | none |
| D | plain resize | random zoom: s ~ U(0.7, 1.3), p = 0.8 (image bilinear, mask nearest) |
| E | as C | intensity (same as B) |

- Evaluation is unchanged for all models: per patient, every slice, against the original 512 × 512
  mask. For C and E, the predicted logits are mapped back to the original pixel grid before
  thresholding.
- The zoom range is fixed here. Disclosure: it was chosen knowing the S3 spacing from the metadata.
  It is a symmetric generic range (±30 %), not fitted to S3.

- **H7 (primary).** C is better than A on S3 (95 % CI of the mean paired delta > 0). The gain is
  larger for the 9 S3 patients with larger spacing than for the 3 at 0.977 mm (exploratory part).
- **H8 (exploratory).** D recovers at least half of the gain of C over A.
- **H9 (exploratory).** Once scale is normalized, intensity augmentation is still equivalent to
  none (E vs C, margin ±0.005).

## E5: Leave-one-center-out (optional, if time allows)

- Design: 3 folds, each center held out once (train/val from the other two), model A and the best
  E4 model, 1 seed. Same per-center train/val counts as the main split.
- Question: is the drop on an unseen center specific to S3?
- All exploratory.

## Amendment 1 (2026-12-15): written after E1 and E2 results were seen

E1 showed that B ≡ A within the margin for all three architectures, and that per-patient S3 Dice
correlates strongly across architectures. E2 showed that S3 errors concentrate at the lung base and in
dense tissue. The experiments below were designed **after** seeing those results, so all of them are
**exploratory**. Their settings are fixed here, before any of them is run. The shared rules and
statistics above apply unchanged: same protocol, 40 epochs, A/B × 3 seeds, S3 used for nothing but
final evaluation.

### E6: 2.5D input (`configs/arch_unet_r18_2p5d.yaml`)

The main-study U-Net (ResNet18, ImageNet) gets each slice plus one neighbour above and one below as
3 channels; the target stays the centre slice. Neighbours are clamped at the volume ends.
Everything else is unchanged, so the only difference from the main study is the z context.

- **H10.** 2.5D A has higher S3 Dice than the main-study 2D A (paired by patient, 95 % CI of the mean delta).
  Expected mainly at the lung base (E2 z regions).
- H1 (B ≡ A) is also checked for this model.

### E7: Custom U-Net from scratch (`configs/arch_custom_unet.yaml`)

A classic U-Net written in this repo (`CustomUNet`: 4 poolings, 32–512 channels, 7.8 M parameters),
trained from random initialization. It differs from the main study in **two** ways at once: its own
architecture, and no ImageNet pretraining. A difference therefore cannot be attributed to either one alone.

- **H11.** Custom U-Net A differs from main-study U-Net A on S3 (two-sided, 95 % CI of the mean paired delta).
- H1 (B ≡ A) is also checked for this model.

### E8: Synthetic intensity stress test (no training)

Question: did augmentation B make the models robust to intensity shifts at all? If it did, its lack of
effect on S3 suggests that the S3 gap is not an intensity shift of this kind.

- The transform of the augmentation, `HU' = HU·s + b` before clipping, is applied to every test CT
  at inference only.
- Grid, fixed now:
  - shift b ∈ {−200, −150, −100, −50, 0, 50, 100, 150, 200} HU at s = 1;
  - scale s ∈ {0.80, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20} at b = 0.
- Runs: all main-study runs (U-Net R18, A and B × 3 seeds), on the internal test set and on S3.
  The E1 architectures are added if time allows.
- **H12.** Outside the training range (|b| > 50 or s outside [0.9, 1.1]), A loses more Dice than B on the internal test.
  Inside the range both stay within 0.005 of their unshifted Dice.

### E9: HU calibration across centers (no training)

Question: is there an intensity (calibration) shift between centers at all? Measured per patient on the
original CT, using only reference tissues that need no manual labels:
- median HU of air outside the body, inside the field of view (body = largest connected component
  above −500 HU, holes filled; voxels below −1500 HU, i.e. padding outside the FOV, excluded);
- the HU of the subcutaneous fat peak (histogram mode inside the body in [−200, −30] HU);
- median HU inside the reference lung mask (already measured).

- **H13.** Air and fat reference values agree across S1, S2 and S3 within ±20 HU (per-center medians),
  while lung HU differs more. That would point to biology or protocol (inspiration depth, 4DCT averaging,
  dependent atelectasis) rather than scanner calibration.

## Deviations

- **E9 fat peak estimator, 2026-12-15.** The pre-registered estimator (mode of the smoothed histogram
  inside [−200, −30] HU) returned the window edge, −30 HU, for 5 of 36 patients: S1-003/004/005 and S3-006/012.
  These are lean patients, where the histogram is still rising toward soft tissue at the edge.
  Only the HU values were looked at, no Dice. The estimator was therefore replaced: the histogram is
  computed over the window ±100 HU, and the highest local maximum strictly inside the window is taken.
  3 patients have no such peak (S1-003, S1-004, S3-012) and are reported as missing (NaN).

- **E4, C and E are not retrained, 2026-12-17** (written before any E4 output was seen). Every train
  and val patient (S1/S2) already has 0.9765625 mm pixel spacing, so the spacing normalization of C
  and E is the identity for them: their preprocessed training data were checked to be byte-identical
  to A's (image, mask, reference mask, positions). Retraining C and E would therefore only repeat
  A and B with the same data, seeds and settings, and add GPU nondeterminism. C and E are instead the
  main-study A and B checkpoints evaluated on spacing-normalized inputs. `evaluate.py` accepts a
  plain-resize run under the spacing config only after it has checked the identity for that run's
  train/val patients. Of the S3 patients, the normalization changes 9 (1.17–1.37 mm); the 3 at
  0.977 mm are unchanged, so for them C ≡ A and E ≡ B.
  Consequences: C − A on the internal test set and on these 3 S3 patients is exactly 0, and the
  H7 subgroup comparison (9 vs 3) is a comparison against zero for the 3.
  Only D is trained (3 seeds).

### Implementation details (clarifications, no change to hypotheses or analyses)

- **E2, 2026-12-15** (written before any E2 output was seen):
  - HU bins use the original 512 × 512 CT read from DICOM, not the 256 training image.
    A voxel at exactly a bin edge goes to the upper bin.
  - HD95 and ASSD pool the pred→ref and ref→pred surface distances (the MedPy definition).
    Surfaces are the mask minus its 6-connected erosion.
  - z regions are equal thirds of the reference lung's extent along the slice position,
    from inferior to superior (base / middle / apex). False positives on slices outside that extent
    are counted separately (`outside`).
  - H4 is read from `fn_dense_share`: false-negative voxels at ≥ −700 HU divided by all false-negative voxels.
    The FN rate per bin (missed share of reference voxels in that bin) is also reported.
  - All values are averaged over seeds per patient first, as for Dice.
- **E9, 2026-12-15.** Air outside the body also excludes voxels at or above the body threshold
  (−500 HU), e.g. the couch, besides the padding below −1500 HU.
- **E4, 2026-12-17** (written before any E4 output was seen):
  - Spacing normalization (`configs/scale_spacing.yaml`): the HU image is resampled linearly
    (INTER_AREA when shrinking), the mask linearly and then thresholded at 0.5. Unlike OpenCV's nearest
    neighbour, this keeps the mask centre-aligned. The canvas is a centre crop/pad to 512 × 512 (pad
    value −1000 HU), followed by the same 512 → 256 resize as the main study.
    The crop removes no reference lung voxel in any of the 36 patients
    (`results/scale_spacing/data_manifest.csv`, `lung_outside_window_fraction`).
  - Mapping back: logits on the model grid are sampled bilinearly at the original pixel centres.
    Original pixels outside the model grid would be predicted as background; there are none
    inside the lung. With a perfect model (reference mask round trip), Dice is 0.983–0.988 for the
    9 resampled S3 patients, against 0.980–0.988 with the plain resize.
  - Zoom (model D, `configs/scale_zoom.yaml`): isotropic, about the image centre, applied after HU
    normalization. The area brought in from outside the image is air (0) and background.
    It acts on all slices of the training set, like the intensity augmentation.
  - Analysis (`python -m lctsc.scale_compare`): paired deltas of seed-mean Dice; bootstrap CIs as
    in the rest of the extension. H8 is the ratio mean(D − A) / mean(C − A) on S3, with a bootstrap
    95 % CI. It is only interpretable if C − A is clearly positive.
