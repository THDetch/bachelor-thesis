# Final Working Plan: SAR-to-Optical Evaluation Paper

**Status:** Single working plan from implementation through manuscript writing.

Save this file in the repository. Record necessary changes briefly in a change log at the bottom. A separate amendment or `success_criteria.md` workflow is not required.

**Main training budget: 30 core runs + 5 discriminator-LR checks = 35 runs.**

Small pixelwise-baseline fits are additional.

**Excluded:** diffusion, F1/F2, new loss functions, overlap-holdout experiments, and additional architecture sweeps.

The objective is a defensible evaluation paper—not a predetermined negative result.

---

## 1. Research question

> How much predictive value do SAR-to-optical models provide on unseen geography beyond simple baselines, and how does adversarial training change spectral accuracy, spatial alignment, and perceptual scores?

Questions:

1. Does the spatial model outperform predictions that ignore SAR?
2. Does it outperform a predictor using only SAR values at the same pixel?
3. What changes when adversarial training is added?
4. Do the conclusions survive different geographic test groups and an external dataset?

Improvement, degradation, configuration dependence, and uncertainty are all valid outcomes.

---

## 2. Existing work

Preserve and reuse the existing experiments as exploratory evidence:

- λ = 0/1/3 comparisons.
- Three-seed finals.
- Ten-band ablation.
- Existing metric evaluations.
- Structural decomposition.

Rules:

- Do not overwrite historical results.
- Correct unsupported interpretations where necessary.
- Do not present existing scores as results from corrected geographic splits.
- Do not assume the approximately 2% test skill is a dataset-wide conclusion.
- Describe new SEN12MS cross-validation as robustness on previously examined data, not untouched confirmation.

---

## 3. Verify geography and build five folds

### 3.1 Dataset

Use the existing **32,000 selected patches**.

Do not expand training to the full patch pool.

### 3.2 Geographic grouping

The development agent must:

1. Check raw geographic footprints across all scenes and seasons.
2. Use all available scene footprints to identify cross-season overlap.
3. Group geographically overlapping scenes together.
4. Treat substantive intersections beyond numerical reprojection tolerance as overlap.
5. Keep each geographic group entirely within one fold.
6. Report nearby but non-overlapping regions separately.

Use actual footprints for final overlap decisions. Bounding boxes may identify candidate pairs.

Use no additional geographic buffer in the main design.

Describe the folds as **geographically non-overlapping**, not statistically independent in every spatial sense.

### 3.3 Fold assignment

Create five approximately balanced folds using:

- Patch counts.
- Seasons.
- Geographic groups.

Use a fixed assignment seed and a documented metadata-only balancing algorithm.

Do not use model scores to choose the assignment.

Report land-cover composition but do not optimize assignment using optical outcomes.

Each fold becomes the outer test set once. The remaining four provide training and internal validation data.

### 3.4 Internal validation

Reserve approximately 10% of each outer training portion:

- Select whole geographic groups.
- Exclude these groups from training.
- Use them for monitoring and limited pixelwise-baseline selection.
- Never use outer test folds for training decisions.

### 3.5 Deliverables before training

Save and inspect:

- Fold manifests.
- Geographic-group definitions.
- Footprint-overlap assertions.
- Fold composition report.
- Nearby-region distance summary.

If geography makes the desired balance infeasible, resolve it using metadata only and document the adjustment.

---

## 4. Baseline ladder

Fit every baseline and its statistics using the relevant fold’s training data only.

| Reference | Input | Purpose |
|---|---|---|
| Global median | No SAR, no season | Constant optical reference |
| Seasonal median | Season only | Season-aware reference |
| Pixelwise MLP | VV/VH at one pixel | Local SAR predictive value |
| Season-aware pixelwise MLP | VV/VH plus season | Effect of explicit season information |
| L1-only spatial network | SAR patch | Spatial regression |
| Adversarial spatial network | Same SAR patch | Effect of adversarial training |

### 4.1 Pixelwise MLP

Initial architecture:

- Three hidden layers.
- 64 units per hidden layer.
- ReLU activations.
- Thirteen output bands.
- L1 loss.
- Three training seeds.

Before fitting:

- Specify optimizer, pixel sampling, batch size, and maximum training budget.
- Define a small, fixed training-duration selection procedure using inner validation only.
- Ensure reproducible sampling across training scenes.
- Save fitted models and statistics.

Do not leave the pixelwise model obviously undertrained.

A lookup-table baseline is not necessary for the core paper.

**Fixed settings (approved 2026-12-20; implemented in `codebase/pixel_mlp.py`):**

- Architecture: 3 × 64 ReLU hidden layers, 13 outputs, tanh output (same [-1, 1] range as the U-Net).
- Inputs: normalized VV/VH (same normalization as the U-Net); the season-aware variant adds four one-hot season flags.
- Loss: L1. Optimizer: Adam, LR 1e-3 (constant, no LR schedule), default betas (0.9, 0.999), batch 4,096 pixels.
- Data: the frozen pixel sample (`build_pixel_sample.py`, 1,000 fixed pixels per patch). Per fold, role `train` pixels for fitting, role `inner_val` pixels for selection; identical for every seed and variant. Training pixels are reshuffled every pass.
- Budget: at most 20 passes over the training-pixel sample.
- Selection: the pass with the lowest mean inner-validation L1 over all 13 bands (first minimum); stop after 3 consecutive passes without a strictly lower value.
- Seeds: 42, 43, 44.
- Fits whose best pass is pass 20 are flagged as still improving and are not extended.
- Outer-test data are never used for fitting or selection.
- Notes on these settings: the LR was not searched (Adam defaults). Early stopping selects the training duration; it does not do what LR decay does, and the MLP has no decay. The large number of training pixels does not rule out overfitting: they come from about 180 scenes per fold and are strongly correlated within scenes; inner-validation selection guards against it, but does not prove its absence.

### 4.2 Interpretation

- The pixelwise comparison measures demonstrated additional predictive value.
- It does not perfectly isolate spatial context from capacity, architecture, and optimization.
- Failure to detect an advantage does not establish that spatial context is useless.
- Document season-information access for every comparison.

### 4.3 Index baselines

Report both existing NDVI/NDWI constant-baseline formulations separately.

Do not choose the favourable formulation after observing test results.

---

## 5. Core experiment: 30 runs

| Setting | Decision |
|---|---|
| Geographic folds | 5 |
| Arms | L1-only and A3-g3 |
| Seeds | 42, 43, 44 |
| Total | 30 runs |
| Generator outputs | 13 bands |
| Primary numerical evaluation | 10 surface bands |
| Secondary numerical evaluation | All 13 bands |

### 5.1 Training controls

Keep the current architecture and recipe except for the documented schedule correction:

- L1-only: λGAN = 0.
- A3-g3: λGAN = 3.
- Same L1 weight, preprocessing, batch size, optimizer settings, and training data.
- 80,000 optimizer-update steps per run.
- Constant learning rate for the first 70%.
- Linear decay over the final 30%.
- No full training epoch at zero learning rate.
- Evaluate the final checkpoint.
- No outer-test checkpoint selection.
- No augmentation or new regularization.

Equal update budgets do not imply identical passes through differently sized datasets.

### 5.2 Pairing

Control initialization and data-loader randomness so paired arms are as comparable as practical.

Matching seed labels alone is insufficient.

### 5.3 Pilot

Before full training, run a short implementation/throughput pilot using training and inner-validation data only.

Do not use outer-fold performance to revise the recipe.

---

## 6. Discriminator sensitivity: 5 runs

Train one additional A3-g3 model per fold:

- Seed 42.
- Discriminator learning rate: 2e-4.
- Core discriminator learning rate: 5e-5.
- All other settings unchanged.

Compare with the corresponding seed-42 core GAN and L1-only models.

### Purpose

Determine whether the alignment result is sensitive to this specific learning-rate change.

### Interpretation

- This is a single-seed sensitivity analysis.
- Higher learning rate does not automatically mean a stronger discriminator.
- Findings do not establish robustness across all discriminator settings.
- Report paired effect sizes and uncertainty.
- Do not select which configuration becomes the core comparison after seeing results.

### Scope

No fresh-critic training in the core plan.

**Total main training: 30 + 5 = 35 runs.**

---

## 7. Validate and run the evaluation

### 7.1 Synthetic metric checks

Before final scoring, test known modifications:

- Brightness shifts.
- Contrast reduction.
- Blur.
- Spatial displacement.
- Added unrelated texture.
- Mixtures of correct and unrelated structure.

These tests establish what metrics detect. They must not be used to manufacture a claim that standard metrics are defective.

### 7.2 Measurements

| Property | Measurements |
|---|---|
| Numerical/spectral accuracy | L1, SAM, NDVI/NDWI errors |
| Predictive value | Skill against seasonal-median and pixelwise baselines |
| Spatial alignment | Mean per-patch band-pass correlation |
| Structure strength and alignment | Amplitude, pooled power, aligned/residual decomposition |
| Perceptual measures | LPIPS and true-/false-colour KID |
| Literature comparability | SSIM/PSNR with explicit ranges |

Keep pooled Fourier coherency secondary.

Do not change the primary alignment estimator after seeing results.

Define handling of:

- Constant images.
- Invalid pixels.
- Undefined correlations.
- Masks and band availability.

### 7.3 Preprocessing

Keep physical clipping constants fixed.

Fit data-derived display windows, metric ranges, and related statistics using each fold’s training portion only.

### 7.4 KID

- Compute separately for each model and fold.
- Use fold-specific training-derived rendering windows.
- Average fold scores using a fixed, documented weighting.
- Do not average image features across model seeds.
- Report internal subset spread separately from population uncertainty.
- Specify feature resampling, repeated-observation handling, and minimum sample requirements.
- Validate the implementation separately from the patch-error bootstrap.

---

## 8. Statistical analysis

### 8.1 Primary outcomes

1. L1-only skill relative to the seasonal-median baseline.
2. L1-only skill relative to the pixelwise SAR baseline.
3. Paired GAN-minus-L1 band-pass alignment.

### 8.2 Aggregation

Report:

- Patch-weighted summaries.
- Ratios of scene-mean errors.

For model m and reference q:

Pooled skill:

S_pool = 1 - [sum_s n_s E_s(m)] / [sum_s n_s E_s(q)]

Scene-balanced error-ratio skill:

S_scene = 1 - [sum_s E_s(m)] / [sum_s E_s(q)]

Here:

- E_s is the mean error within scene s.
- n_s is its evaluated patch count.

Do not substitute the arithmetic mean of individual scene skill ratios.

### 8.3 Uncertainty

Use a tested paired procedure that:

- Resamples whole geographic groups within outer folds.
- Preserves model pairing.
- Accounts for observed training-seed variability.
- Recomputes skill from error sums inside every replicate.

Also report:

- Geography-only uncertainty.
- Seed-only uncertainty.
- Per-fold results descriptively.
- Leave-one-geographic-group-out influence.

State:

> These are conditional uncertainty summaries for the realized folds and fitted models. They do not fully capture variation from drawing different training datasets or dependence created by overlapping CV training sets.

Do not treat five folds as five independent experimental replications.

### 8.4 Interpretation

- Report effect sizes and intervals.
- An interval containing zero does not establish no effect.
- Do not claim equivalence without a justified, predefined equivalence margin.
- Do not convert arbitrary thresholds into claims about practical application utility.

### 8.5 Failure handling

- Retain every completed run regardless of discriminator margins or performance.
- Log crashes and numerical failures.
- Retry once with the same recorded configuration and seed.
- Report persistent failures and incomplete paired comparisons.
- Do not silently replace seeds or average mismatched pairs.

If an implementation bug is discovered:

- Document it.
- Correct it.
- Repeat affected experiments consistently.

A frozen protocol does not require preserving known errors.

---

## 9. External evaluation: SEN12TP

### 9.1 Compatibility check

Verify before performance scoring:

- SAR calibration, units, preprocessing, and polarizations.
- Optical bands, scaling, offsets, and processing level.
- Resolution and registration.
- Cloud masks and valid-pixel criteria.
- Acquisition dates.
- Geographic overlap with all SEN12MS regions.
- Dataset version and licensing.

Define inclusion rules and a minimum usable cohort before inspecting model results.

Document optical-processing differences; perform official unit decoding only; do not harmonize radiometry.

### 9.2 Frozen evaluation

Evaluate the 30 core CV models without fine-tuning.

- Compare GAN and L1 on identical external locations.
- Average per-model metrics, not predictions.
- Pair models with their own fold-trained baselines.
- Resample external geographic units jointly across models.
- Treat the fold-trained models as a fixed, dependent collection.

### 9.3 Outcomes

Primary:

- GAN-minus-L1 band-pass alignment.

Secondary:

- Numerical errors.
- Baseline-relative skill.
- Other compatible metrics.

Report radiometric and acquisition-shift limitations.

### 9.4 Scope and interpretation

Describe this as:

> External zero-shot robustness under dataset shift.

Do not:

- Attribute differences solely to timing.
- Assume correlation eliminates processing differences.
- Tune on external outcomes.
- Treat multiple fold-trained models as independent confirmations.

The old finals and five LR-check models are not required on SEN12TP.

If compatibility fails, stop this block and document why. Do not improvise performance-driven preprocessing.

---

## 10. Literature audit and reproducibility

### 10.1 Literature audit

Run a focused audit in parallel.

Record:

- Geographic versus patch-level splits.
- Demonstrated, possible, or unreported overlap.
- Baselines.
- Metric settings.
- Output bands.
- Seeds and uncertainty.
- Available code and manifests.

Document search and inclusion rules.

Verify original sources before alleging leakage or claiming novelty.

### 10.2 Release package

Prepare:

- Fold manifests.
- Geographic overlap checks.
- Training and evaluation configurations.
- Baseline implementations.
- Synthetic metric tests.
- Per-scene/per-seed results.
- Statistical and figure scripts.
- Checkpoints where feasible.

---

## 11. Writing and stopping rule

### 11.1 Start writing during implementation

Draft:

- Introduction and questions.
- Verified related work.
- Data and geographic protocol.
- Baselines.
- Evaluation methods.

Write results and conclusions after the planned analyses.

### 11.2 Expected paper structure

1. Predictive value beyond simple baselines.
2. Effect of adversarial training.
3. Structural decomposition.
4. Geographic variability and LR sensitivity.
5. External robustness.
6. Evaluation recommendations and limitations.

### 11.3 Stop after the planned work

Do not automatically add:

- Diffusion.
- Additional λ values.
- Seeds because an interval is inconvenient.
- F1/F2.
- Overlap-holdout studies.
- New datasets.
- Downstream tasks.

Additional experiments require a specific unresolved validity problem, not a desire for stronger-looking results.

---

## 12. Execution order

1. Verify geography and conduct the literature audit.
2. Prepare and approve fold manifests.
3. Finalize baseline fitting, metric definitions, and statistical code.
4. Pass synthetic and implementation tests.
5. Run the short training pilot.
6. Fit baselines and execute the 35 main runs.
7. Score outer folds and perform the planned analysis.
8. Complete compatible frozen SEN12TP evaluation.
9. Consolidate figures, release materials, and manuscript.
10. Stop and submit after internal review.

Do not inspect outer-fold results to change unfinished training configurations.

---

## 13. Immediate instruction to the development agent

Implement this plan in stages.

First:

1. Verify geographic grouping.
2. Prepare fold manifests and composition reports.
3. Finalize baseline fitting settings.
4. Specify and test statistical procedures.
5. Run synthetic metric checks.

Return a concise readiness report before launching the 35 main runs.

Flag concrete implementation blockers. Do not reopen the overall research scope without a specific validity reason.

---

## 14. Success criterion

A reproducible paper showing:

- What predictive value the tested models provide beyond simple baselines.
- How spectral accuracy, spatial alignment, and perceptual scores agree or disagree.
- How conclusions vary across geographic samples and discriminator settings.
- Whether the central comparison persists under external dataset shift.

Publication readiness depends on novelty and evidence quality, not experiment count.

---

## Change log

Record necessary changes here:

| Date | Change | Reason | Results already inspected? |
|---|---|---|---|
| — | Initial working plan | Agreed research scope | Existing exploratory results only |
| 2026-12-20 | Folds frozen: `codebase/geo_folds/fold_manifest.csv` (sha256 `8e03fdd3…f2719`, commit 521e76c), built by `build_geo_folds.py` (known-answer test 28/28 locally and on the remote). Overlap from all 180,662 patch footprints; patches overlap when the shared area is thicker than 10 m; 10 overlapping scene pairs, 242 groups; 5 folds of 6,399–6,401 patches (1,599–1,601 per season); inner validation 10% (640 per season), whole groups. | Section 3 deliverables approved | Fold metadata and S2 land-cover proxy only; no model results |
| 2026-12-20 | Land-cover composition reported with the S2 NDVI/NDWI proxy only; the SEN12MS IGBP tiles are not on the remote. | Section 3.3 asks for land-cover composition; the proxy covers it | No |
| 2026-12-20 | Fold data are read from the existing `X/y_{train,val,test}.npy` through the manifest's `source_split` / `source_row`, not from a rebuilt pooled array. | Same patches, no 100+ GB copy | No |
| 2026-12-20 | Pixelwise-MLP settings fixed (section 4.1). The one choice not in the approved list, the tanh output layer, was made to match the U-Net's output range. | Section 4.1 requires settings before fitting | No |
| 2026-12-20 | Training fold mode (`FOLD=k`): update t of T = 80,000 uses lr × min(1, (T − t + 1) / D) with D = 24,000, so the last update runs at lr / D; weights are initialized right after reseeding and the train shuffle has its own seeded generator (initial-weight and batch-order fingerprints logged for pairing); the early-abort rule is disabled and only logged (section 8.5); snapshots every 10 epochs; scoring uses the final weights. | Sections 5.1, 5.2, 8.5 | No |
| 2026-12-20 | Development pilot before the 35 runs (development diagnostic, not in the final inventory): A3-g3 seed 42 on fold 0 at lr_D 5e-5 and 2e-4, full 80,000-update recipe, only lr_D differs (pairing verified), runs under `codebase/trained_dev/`. Scored on fold 0's inner_val only (`eval_dev_pilot.py`): stability, trajectories, losses and margins, L1, band-pass alignment, LPIPS and KID with fold-0 training windows, paired differences with geographic-group intervals. Decision rules: never pick the LR for higher alignment alone; document clear numerical failure or sustained collapse; if both train competently with different fidelity–perception tradeoffs, keep the core recipe and the planned lr_D checks; any change to the core recipe is proposed for approval first; inconclusive evidence is reported, with no added LRs, seeds or configurations. The 35 main runs wait for this pilot. | The inherited lr_D was set in exploratory runs and the audit left D strength unresolved; check the setup before final training | No |
| 2026-12-20 | The pixelwise-MLP notes in section 4.1 were added to correct two claims made in discussion: early stopping does not do what LR decay does, and many correlated pixels do not rule out overfitting. | Accuracy | No |
| 2026-12-21 | Development pilot extended (still a development diagnostic on fold 0's training and inner_val roles only): (a) one L1-only run, fold 0, seed 42, same 80k recipe, paired with the GAN pilots (same initial weights and batch order; config differs only in arm and lambda_GAN); (b) `eval_dev_ladder.py`: median (all / per season), pixelwise MLP (both variants, seed 42), L1-only and both GAN pilots scored with the same metric code, SAM added, L1 skill vs the per-season median and paired differences with geographic-group intervals; (c) `show_dev_panels.py`: fixed model-blind panels (2 scenes per season, evenly spaced, middle patch) of inner_val and of training patches, true and false colour with fold-0 training stretches, IDs saved, stored arrays re-derived from the raw GeoTIFFs to verify band order and normalisation; (d) `check_train_gap.py` (done): same-metric eval() scoring of the final weights on a fixed training sample vs inner_val; (e) literature audit of published SEN12MS SAR-to-optical results (split, bands, metrics, figure selection) started. A random-split benchmark run was discussed and deferred. | Plausibility of outputs against published work; reviewer trust in the experimental basis | Inner-val results of the two GAN pilots and the train-gap check inspected; no final-run settings changed |
| 2026-12-19 | §9.1: "Resolve optical-processing differences explicitly" replaced by "Document optical-processing differences; perform official unit decoding only; do not harmonize radiometry." | No principled L2A-to-TOA conversion exists; a conversion chosen after loading the data would be performance-driven preprocessing | No (no SEN12TP data loaded) |