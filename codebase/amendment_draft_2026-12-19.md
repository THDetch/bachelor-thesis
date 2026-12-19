# DRAFT amendment, 2026-12-19: grouped cross-validation, baseline ladder, external evaluation

**Status: draft for review. Not registered.** It becomes binding only when it is appended to
`success_criteria.md` in a commit that comes before any run, fit or score it describes. Every item
marked **OPEN** must be decided, and the decision written in, before approval. No training,
pipeline change or scoring happens before then.

Context: the audit of 2026-12-19 (`audit_report_2026-12-19.md`) and the reviewer exchange that
followed. The existing study (20-epoch arms, the nine 13-band finals, the 10-band ablation,
Block A) remains the **exploratory record**. Nothing in it is overwritten or re-labelled, and its
registered verdict is not revisited.

---

## 1. Research questions

No direction is assumed for either question. Near-zero skill, clear skill, an adversarial
advantage, an adversarial cost, or an inconclusive result are all valid outcomes and will be
reported as found.

- **Q1, predictive value.** On geography unseen in training, how much do SAR-to-optical models
  reduce error relative to (a) predictors that use no SAR and (b) a predictor that uses SAR at the
  same pixel only?
- **Q2, effect of the adversarial term.** With everything else fixed, how does adding the
  adversarial loss (A3-g3 vs L1-only) change target-aligned spatial structure, numerical and
  spectral error, and perceptual or distributional scores?
- **Q3, robustness.** (a) Do the Q1/Q2 answers hold for one predetermined alternative
  discriminator learning rate? (b) Do they hold on a frozen external cohort (SEN12TP)?

Out of scope for this amendment: diffusion or other model families, new λ values, repeating
A3 (λ = 1), the overlap/disjoint holdouts, F1/F2, augmentation.

## 2. Transparency statement (goes into the paper as written)

- The cross-validation (CV) reuses all 252 SEN12MS scenes. All of them have been examined in
  this project, directly or through aggregate results.
- The training recipe was developed on the current validation scenes (30 of 252), which will sit
  in CV test folds: λ = 3, the discriminator configuration, the lr_D = 5e-5 handicap, the
  schedule and the criteria. The test scenes informed later analyses.
- The CV is therefore **a robustness analysis on previously examined data, not confirmation on
  untouched data**. The only evaluation in this amendment on data not yet used is §8 (SEN12TP).
- Sensitivity line, reported beside every CV headline: the same estimand computed without the
  30 original validation scenes, the scenes the recipe was tuned on.

## 3. Data and geographic grouping

### 3.1 Patch pool

- Default: the existing 32,000 selected patches, with the same MD5 selection of 8,000 per
  season and the same preprocessing and normalisation.
- Effect: each CV training set is about 25,600 patches, close to the existing study's 25,697.
  Only the split changes.
- **OPEN-1:** keep the 32,000-patch pool (recommended: comparable, cheap), or use all 180,662
  patches (about 700 GB float32; a different question about data quantity).

### 3.2 Footprints

- Read the bounds of **every** SEN12MS patch of all 252 scenes from the raw GeoTIFFs, not only
  the selected ones. Reproject each scene's patches into one common CRS per candidate pair, as
  `check_data_integrity.py` already does.
- Two scenes are **linked** if any of their patch pairs overlaps by more than 1% of patch area,
  **or** their scene bounding boxes lie within a buffer distance d of each other.
- **OPEN-2:** buffer d = 0 m (exact overlap only), d = 2.56 km (one patch width), or larger.
  Larger buffers guard against nearby spatial dependence but merge more scenes.
- Expected under d = 0: the 10 known linked pairs (3 test-train, 7 train-train) plus any found
  only among unselected patches.

### 3.3 Geographic groups

- Groups are the connected components of the link graph (union-find). A group can span several
  seasons. Every group is assigned to exactly one fold.
- Report: number of groups, group-size distribution in scenes and in patches, and which seasons
  each multi-scene group spans.

### 3.4 Fold assignment (metadata only)

1. Fix the assignment seed, 20261219.
2. Draw 10,000 random assignments of groups to 5 folds.
3. Keep only candidates that meet both constraints:
   - each fold's patch total is within ±5% of 6,400;
   - each fold's season share is within ±3 percentage points of 25% for every season.
4. Among the feasible candidates, choose the one with the smallest imbalance:

   I = Σ_f Σ_season (patches_f,season − mean)² / mean²

   Ties go to the lowest candidate index.
5. If no candidate is feasible, relax the season tolerance in steps of 1 point and record each
   relaxation.

Rules for the assignment:
- No largest-first ordering. This removes the scene-size bias the audit found.
- Inputs are only scene ID, season, patch count and footprint. Model outputs and performance
  metrics are never used.
- **OPEN-3:** whether land-cover composition from ground-truth NDVI/NDWI enters I as well. It
  uses targets but not model outputs. Recommended: **no**; report composition per fold instead.

Deliverables, committed before any training:
- `cv_manifest.json` (scene → group → fold) and its SHA-256 hash;
- a composition report per fold: scenes, patches, seasons, scene sizes, land-cover proxy,
  minimum distance to other folds.

### 3.5 Inner validation (monitoring only)

- Within each outer fold's training groups, set aside an inner validation subset of about 10% of
  patches, selected by the same algorithm with seed 20261219 + fold.
- It is used for: the 128-patch probe, `history.csv` monitoring, divergence checks and the
  carried-over abort rule (§5.4).
- **No model selection happens anywhere.** The checkpoint is always the final iterate of the
  fixed schedule. The outer test fold is never read during training, monitoring or any decision.
- **OPEN-4:** (a) exclude the inner set from training (about 23,000 training patches; clean
  monitoring), or (b) train on all outer-training patches and draw the probe from a small
  excluded set of about 2% (closer to the old training size). Recommended: (a).

## 4. Baselines (fitted per fold on that fold's training patches only)

Every baseline is fitted with the same pixel sampling as `baselines.py`: every 4th training
patch, 1,000 random pixels per patch, seed 42. Fitted statistics are saved per fold.

| id | baseline | uses SAR | uses season label | role |
|---|---|---|---|---|
| B0 | global per-band median | no | no | reference without SAR or season |
| B1 | per-season per-band median | no | **yes** | the existing no-skill reference |
| B2 | pixelwise SAR predictor, no season input | yes (VV, VH at the same pixel) | no | **information matched to the U-Net** |
| B2s | B2 plus season one-hot | yes | yes | matched to B1 |
| B2-lut | per-season 2D-binned (VV, VH) → per-band median lookup | yes | yes | interpretable secondary |
| IDX | NDVI/NDWI from B1 median bands; per-season median index | no | yes | index baselines (lower skill of the two used in text, as in Block A) |

- **The U-Net receives no season label.** Its 256×256 SAR context can carry seasonal cues
  implicitly. Comparisons with B1 and B2s therefore give the baseline information the model does
  not have; comparisons with B2 do not. This is stated with every number.
- **B2 specification (OPEN-5, fix before approval):**
  - an MLP on the 2 normalised inputs, 3 hidden layers of 64 units with ReLU, 13 outputs;
  - L1 loss, Adam lr 1e-3, batch 65,536 pixels, a fixed 20 passes over the sampled pixels;
  - final iterate, no tuning against any outer fold;
  - one sanity check on the inner validation set is allowed, for convergence only;
  - seeds 42/43/44, reported as a seed mean.
- **B2-lut specification:**
  - 64 × 64 bins over the clip ranges;
  - an empty bin falls back to the per-season median;
  - bins with fewer than 20 pixels are merged with their nearest non-empty neighbour.
- Interpretation rules:
  - An advantage of the U-Net over B2 supports added predictive value beyond per-pixel
    backscatter.
  - No clear advantage does not show that spatial context is useless.
  - The two also differ in architecture, capacity and optimisation.
  - An interval including zero is not evidence of equivalence.

## 5. Core experiment

### 5.1 Arms and recipe

- **Arms:** L1-only (λ = 0) and A3-g3 (λ = 3), the finals configuration otherwise unchanged:
  - LSGAN, D targets 0.9/0.0, mismatch term, `lambda_L1` = 100;
  - lr_G 1e-4, lr_D 5e-5, batch 16;
  - same G and D architectures, no dropout, no augmentation, `cudnn.benchmark`.
- **Seeds:** 42, 43 and 44 for each fold and arm. Within a fold, the same seed gives the same
  initialisation and data order for both arms, so the comparison is paired.
- **Why 3 seeds:** in the finals, the interval widths of the paired arm differences are similar
  for seeds and scenes on val:
  - L1 difference: seed 0.0049 vs scene 0.0034;
  - band-pass correlation difference: seed 0.027 vs scene 0.032;
  - source: `reports/block_a_analysis.txt` §3.

  So seed variation is not negligible for Q2.
- **Training budget, OPEN-6:**
  - (a) 50 epochs: iterations vary with fold size, within ±5%;
  - (b) a fixed number of iterations, equal for every fold and arm (for example 80,000), with an
    iteration-level schedule.

  Recommended: (b), so that exposure is identical everywhere.
- **LR schedule endpoint, OPEN-7:** the current schedule runs its last epoch at lr = 0 (audit
  §2).
  - (a) fix it so the last update uses lr > 0 and the decay reaches 0 at the end; or
  - (b) keep it for comparability with the finals.

  Recommended: (a), documented as a recipe change. Its effect is not separately estimated.
- **Evaluation mode:** `netG.eval()` (BatchNorm running statistics), the same as now.
- **Preprocessing:** the clip constants are physical and fixed (S1 [−25, 0] / [−32.5, 0] dB,
  S2 [0, 10000] DN), so they are not refitted. Everything data-derived **is** refitted per fold
  on that fold's training patches:
  - baseline medians;
  - KID/LPIPS/figure stretch windows (p2–p98);
  - per-band ranges for the range-scaled metrics (p1–p99);
  - SAR-structure tercile edges.

### 5.2 Run inventory

| block | folds | arms | seeds | runs |
|---|---|---|---|---|
| core | 1-5 | L1-only, A3-g3 | 42, 43, 44 | 30 |
| discriminator sensitivity (§7) | 1-5 | A3-g3, lr_D alternative | 42 | 5 |
| **total** | | | | **35** |

Baselines B2 and B2s add 2 × 3 seeds × 5 folds small MLP fits, a few minutes each on CPU or GPU.

### 5.3 Failure handling

- A crash or NaN is rerun once with the identical config and seed, and documented.
- A second failure is reported as a failed run.
- No run is ever dropped for its results.

### 5.4 Carried-over abort

- If an A3-g3 run's real/fake margin M, pooled on the inner probe over the last 3 epochs (or the
  last 3 × 1/50 of iterations), has a lower bootstrap bound ≤ 0, that run is reported as
  "non-adversarial".
- Such a run is excluded from claims about what the discriminator contributes, but kept in every
  table, flagged.

## 6. Estimands

### 6.1 Notation

- Each scene s belongs to exactly one fold. Its predictions come from that fold's models: m
  denotes a model or baseline, k a seed.
- n_s = number of evaluated patches in s.
- B = the scored band set. **OPEN-8:** the 10 surface bands (recommended: atmospheric bands are
  not SAR-observable) or all 13. The other set is reported as secondary.
- Per patch i, the error is

  e_i(m) = (1 / (|B| · 65536)) · Σ_b Σ_pixels |ŷ − y|

  in normalised units.
- Scene error: E_s(m) = (1 / n_s) · Σ_{i∈s} e_i(m).
- Per-patch alignment r_i(m) = the mean over B2, B3, B4, B8 of the Pearson correlation between
  the DoG(σ = 2) − DoG(σ = 8) residuals of prediction and target. This is exactly the existing
  `bp_corr_10m`.
- For a seeded model, every quantity is first averaged over the seeds used in a replicate (§9).

### 6.2 Skill (Q1)

- **Pooled (patch-weighted) skill**, model m vs reference q:

  S_pool(m | q) = 1 − Σ_s n_s E_s(m) / Σ_s n_s E_s(q)

  Each scene's weight is proportional to n_s · E_s(q), so high-error reference scenes dominate.
- **Scene-weighted skill:**

  S_scene(m | q) = 1 − Σ_s E_s(m) / Σ_s E_s(q)

  Each scene counts equally in both sums.
- **Descriptive only:** the median over scenes of 1 − E_s(m)/E_s(q). The mean of per-scene
  skills is not used, because it is unbounded below.
- Also reported:
  - per season (scenes grouped by their season);
  - per fold (5 values, descriptive);
  - leave-one-group-out: the largest absolute change in each primary estimand.

### 6.3 Alignment (Q2)

- Arm-level alignment ρ(m) = Σ_s Σ_{i∈s} r_i(m) / Σ_s n_s (patch-weighted; the existing
  estimator). Scene-weighted version: (1/S) · Σ_s mean_{i∈s} r_i(m), secondary.
- **Paired alignment difference:** Δρ = ρ(A3-g3) − ρ(L1-only). It is computed on identical
  patches, pairing seeds within each fold.

### 6.4 Primary outcomes

One per question. Each gets its own interval; no family-wise claim is made across them.

| id | question | estimand |
|---|---|---|
| P1 | Q1a | S_pool(L1-only \| B1) |
| P2 | Q1b | S_pool(L1-only \| B2): U-Net vs pixelwise SAR, information-matched (no season) |
| P3 | Q2 | Δρ |

**Proposed practical thresholds (OPEN-9, fix before approval):**
- skill differences of |0.05| or more are practically relevant;
- |Δρ| of 0.02 or more is practically relevant (about 10% of L1-only's current level).

Reading of each primary outcome against its threshold δ:
- the interval lies entirely beyond +δ or −δ: a practically relevant effect in that direction;
- the interval excludes 0 but does not clear δ: a detectable but small effect;
- the interval includes 0: inconclusive. This is not equivalence. Equivalence is claimed only if
  the interval lies entirely within (−δ, +δ).

### 6.5 Secondary outcomes (descriptive, intervals reported, no verdicts)

- S_scene for P1 and P2.
- S_pool and S_scene for A3-g3 against B0, B1, B2, B2s and B2-lut.
- S_pool(L1-only | B2s), the season-matched comparison.
- L1 over the other band set; SAM; NDVI/NDWI MAE against the IDX baselines.
- Block A pooled passband estimators: power ratio, R, β, unaligned power.
- Δρ scene-weighted; the high-pass correlation difference.
- LPIPS.
- KID (true and false colour, with fold-specific stretch windows; §9.4).
- SSIM and PSNR, both fixed-range and band-range forms, for literature comparability, with units
  stated.
- Per-season and per-stratum versions of P1–P3.
- The §2 sensitivity line (without the 30 original val scenes) and a line without the
  snow scene `ROIs1158_spring_26`. Both are labelled sensitivity analyses.

## 7. Discriminator sensitivity (Q3a)

- **One alternative:** lr_D = 2e-4. That is 4× the current value and 2× lr_G: the
  conventional two-timescale direction, as already proposed in the 2026-10-25 TTUR note.
  Everything else is identical to core A3-g3.
- **Folds and seeds:** all 5 folds, seed 42 only, so all 252 scenes are covered. Each run is
  paired with core A3-g3 seed 42 and L1-only seed 42 of the same fold.
- **OPEN-10:** 5 folds × 1 seed (recommended: geographic coverage) or 2 predetermined folds
  × 3 seeds (seed coverage).
- No L1-only rerun is needed: with λ = 0, D does not affect G.
- **Estimands:**
  - D1 = ρ(A3-g3, lr_D 2e-4) − ρ(A3-g3, lr_D 5e-5);
  - D2 = ρ(A3-g3, lr_D 2e-4) − ρ(L1-only), the alignment gap under the alternative;
  - KID and LPIPS differences, descriptive.
  - Uncertainty: §9 with the seed dimension fixed at 42 for all arms.
- **Fresh critic, descriptive only:**
  - Purpose: compare how detectable the generated outputs are with how well the training D
    separated them.
  - Method: train a new PatchGAN of the same architecture on frozen outputs of the core seed-42
    A3-g3 run of each fold against real targets from that fold's training patches.
  - Report the held-out AUC on the fold's inner validation patches, together with the training
    D's AUC computed on the same patches.
  - Neither number gates any run.
- **Reading, fixed before results** (δ_ρ = the OPEN-9 threshold, p3 = the P3 point estimate):
  - D2's interval excludes 0 on the same side as P3 and |D2| ≥ |p3| / 2: "the alignment
    difference holds at both discriminator learning rates tested".
  - |D2| < |p3| / 2 and D1's interval excludes 0 in the direction of L1-only: "configuration
    dependent: the stronger discriminator reduces the alignment gap".
  - Any other pattern: "inconclusive for the discriminator learning rate".
  - In every case, the claim is limited to the two values tested. If the alternative fails §5.3
    or §5.4, that is reported as a result, not rerun at another value.
  - **The main comparison (Q2) stays the core recipe whatever this shows.** The alternative is
    never promoted to the headline.

## 8. External evaluation on SEN12TP (Q3b)

### 8.1 Compatibility checklist

Gate: every item is verified and documented before any SEN12TP target is loaded for scoring.

1. **S1:** product (GRD IW), calibration (σ⁰, as in SEN12MS, or γ⁰), units (dB or linear),
   terrain correction and DEM, speckle filtering, pixel spacing, polarisations. The same clip
   constants are applied; the fraction of pixels outside the clip range is reported against the
   SEN12MS training fraction.
2. **S2:** processing level. It is L2A (bottom-of-atmosphere) against SEN12MS's top-of-atmosphere
   mosaics, so the radiometry is not interchangeable.
   - Band list: L2A has no B10. Scoring is on the surface bands present in both datasets.
   - DN scaling and offset: check the BOA_ADD_OFFSET of processing baseline 04.00 and later.
   - Resampling of the 20 m and 60 m bands to 10 m.
   - Cloud-probability band and the valid-pixel rule.
3. **Geometry:** CRS, the 10 m grid, S1/S2 co-registration, patch size; tiling to 256 × 256 with
   a declared stride (no overlap between evaluated patches).
4. **Geography:** footprint check against all patches of all 252 SEN12MS scenes, with the buffer
   d of OPEN-2. Overlapping SEN12TP locations are excluded before scoring.
5. **Time:** acquisition dates, giving a season label for the seasonal baselines.
6. **Licence and versions:** dataset version and DOI (10.5281/zenodo.7342060).

If any item shows an incompatibility that a documented, target-independent transform cannot
resolve, stop and revise this section as a new amendment before scoring.

### 8.2 Frozen protocol (zero-shot)

- **Models:** all 30 core CV models and the 5 lr_D models, with no fine-tuning.
  - **OPEN-11:** whether the existing six 13-band finals (L1-only and A3-g3, trained on the
    original split) are scored as well, as a secondary line.
- **Cohort:** every compatible SEN12TP patch after §8.1, chosen by fixed rules only (validity,
  cloud probability, geography). No selection by performance.
- **Aggregation:**
  1. For each model, compute every estimand on the full cohort.
  2. Average over the 5 fold-models with the same arm and seed. This averages metrics, not
     predictions; no ensembling.
  3. That gives 3 values per arm (seeds 42–44). Paired differences use identical patches and the
     same (fold, seed).
- **Primary external outcome:** Δρ (P3 transferred).
- **Secondary:** L1 skill against B1/B2 refitted on SEN12MS training data. These are confounded
  by L1C/L2A differences, which are not affine in general, and are reported with that limit.
  - **OPEN-12:** whether to also fit baselines on a separate SEN12TP fitting subset (it uses
    external targets but no model information).
- **Uncertainty:** §9, with SEN12TP's own location/scene unit as the group.
- **Scored once.** The script refuses to overwrite unless `FORCE=1`, and `FORCE=1` is for crash
  recovery only.
- **Wording:** "external zero-shot robustness under dataset shift". Differences are not
  attributed to acquisition timing alone.
- **Not part of this amendment:** training and testing within SEN12TP. That is a separate
  replication question and needs its own amendment.

## 9. Uncertainty

### 9.1 Units

- Resampling unit: the **geographic group** (§3.3), not the patch and not the fold.
- **OPEN-13:** stratum = the group's majority season (recommended), or no stratification.

### 9.2 Procedure

Two-stage paired bootstrap, B = 10,000 replicates, bootstrap seed 12345. In each replicate:

1. Within each stratum, resample groups with replacement. Each group brings its out-of-fold
   patches and their predictions from its own fold's models.
2. For each fold, resample the seed index k ∈ {42, 43, 44} three times with replacement.
   - The same draw is used for both arms (pairing).
   - For a model with only one seed, the seed is fixed.
   - Per-patch values are averaged over the drawn seeds.
3. Recompute every estimand **from resampled sums**: numerator and denominator sums of model and
   baseline over the drawn groups. Skill and Δρ are recomputed inside the replicate; nothing is
   averaged before the ratio.

Report percentile 95% intervals. Also report two one-source intervals: a groups-only interval
(seeds averaged) and a seeds-only interval (groups fixed), so the reader can see which source
dominates.

### 9.3 Interpretation limits (stated in the paper)

- Intervals are **conditional on the fold partition**. They describe variation from test
  geography and from training seeds.
- The five CV training sets overlap, so the five folds are not independent replicates. No
  t-interval or test across folds is computed; the 5 per-fold values are shown descriptively.
- No unbiased variance estimator exists for CV in general (Bengio & Grandvalet 2004, JMLR 5;
  verify the citation before use). Variation due to training-set composition is captured only
  partly, through seeds.
- With 3 seeds, the seed component of the interval is coarse. This is a known limitation, not
  something to fix by adding seeds after results.

### 9.4 KID

- Inception features are computed once per patch and cached. In each replicate, KID is recomputed
  on the resampled groups' features, using a fixed subset size of 1,000 and 100 subsets.
- The within-computation subset spread is reported separately and is **not** used as a population
  interval.
- Stretch windows are fold-specific (§5.1). **OPEN-14:** pool all out-of-fold outputs into one
  KID per seed (single stretch window from all training data), or compute KID per fold and
  average across folds.

### 9.5 Tests before use

- The bootstrap code must pass a known-answer test on synthetic data, covering ratio-of-sums,
  pairing and stratification.
- It is then run once on the existing finals as an exploratory check, labelled as such.

## 10. Execution order, approval gates, freeze and stopping rule

| step | what | GPU | gate before the next step |
|---|---|---|---|
| 0 | Decide every OPEN item; append this amendment to `success_criteria.md` in its own commit | no | **G0:** user and reviewer approval |
| 1 | Footprints of all patches → groups → fold assignment → manifests, hash, composition report | no | **G1:** manifests approved from metadata only; committed |
| 2 | Code: CV data loading by manifest, per-fold fitted statistics, baselines B0–B2-lut, bootstrap, synthetic metric tests (contrast, shift, blur, unrelated texture, brightness, mixtures); local smoke tests on synthetic data with `REPORTS_DIR` set | no | **G2:** all known-answer tests pass; review of code diffs |
| 3 | Pilot: 1 fold, both arms, 1 seed, at most 1 epoch, for throughput and health only. Only crash, NaN and throughput are read; no metric is opened | yes, small | **G3:** pilot healthy; final run inventory confirmed |
| 4 | 35 runs (§5.2) in a fixed interleaved order (fold, arm, seed), plus the B2/B2s fits | yes | all 35 runs and fits finished or failed per §5.3 |
| 5 | Outer-fold scoring of all models and baselines, **once**, after step 4 is complete; then the analysis per §6 and §9 | yes, inference | — |
| 6 | SEN12TP: §8.1 checks (can run in parallel with steps 1-4, since they use no outcomes) → **G4** → frozen scoring once | yes, inference | — |

- **Freeze condition:** no outer-fold metric is computed for any model until all 35 runs are
  complete. Training curves on inner validation may be watched for health only.
- **Stopping rule:**
  - After steps 5 and 6 the experiment list is **frozen**.
  - Seeds, folds or configurations are not added in response to interval widths or significance.
  - Later additions (for example a diffusion comparator or a second lr_D value) require a new
    dated amendment, are labelled post-hoc, and do not replace any primary outcome.
- **Paper reporting:**
  - every primary and secondary outcome registered here is reported, including null and reversed
    results;
  - the exploratory record (finals, Block A) is reported as the development history, separate
    from the CV results.

## 11. Open choices to resolve before approval

| id | choice | recommended default |
|---|---|---|
| OPEN-1 | patch pool: 32,000 selected or all 180,662 | 32,000 |
| OPEN-2 | geographic buffer d | 0 m (exact overlap), plus a reported count of scene pairs within 2.56 km |
| OPEN-3 | land cover in the fold-balance criterion | no; report it per fold |
| OPEN-4 | inner validation excluded from training, or a small probe-only set | excluded (about 10%) |
| OPEN-5 | B2 MLP architecture and fit settings | as in §4 |
| OPEN-6 | budget: 50 epochs or a fixed iteration count | fixed iterations, equal everywhere |
| OPEN-7 | fix the lr = 0 final epoch | fix it, documented |
| OPEN-8 | primary band set | 10 surface bands |
| OPEN-9 | practical thresholds | skill 0.05; Δρ 0.02 |
| OPEN-10 | lr_D runs: 5 folds × 1 seed or 2 folds × 3 seeds | 5 × 1 |
| OPEN-11 | also score the old finals on SEN12TP | yes, as a secondary line |
| OPEN-12 | SEN12TP-fitted baselines | no for primary; optional secondary |
| OPEN-13 | bootstrap stratum | majority season of the group |
| OPEN-14 | KID aggregation across folds | per fold, then averaged |

Also decide before G0: whether the paper's primary band-pass correlation remains the
patch-weighted mean of per-patch correlations, for continuity with the registered verdict
(recommended), or switches to the pooled real coherency R from Block A. The other becomes
secondary.
